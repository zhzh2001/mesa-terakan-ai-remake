/*
 * Copyright © 2024 Vitaliy Triang3l Kuzmin
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#include "terakan_descriptor.h"
#include "terakan_nir.h"
#include "terakan_push_constants.h"

#include "util/macros.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>

/* Whether an unnormalized sampler may legally be used with this instruction.
 *
 * VUID-RuntimeSpirv-None-06479 and the "Unnormalized Texel Coordinate Operations" section restrict
 * a sampler created with `unnormalizedCoordinates` to a single-level, single-layer 1D or 2D image
 * sampled with an explicit level of detail, without a depth comparison, projection, offset or
 * gather. Every other texture instruction therefore cannot observe such a sampler, and is left
 * alone so the common implicit-derivative `texture()` path keeps costing nothing.
 */
static bool
terakan_nir_tex_may_be_unnormalized(nir_tex_instr const * const tex)
{
   switch (tex->op) {
   case nir_texop_txl:
   case nir_texop_txd:
      break;
   default:
      return false;
   }
   if (tex->is_array || tex->is_shadow) {
      return false;
   }
   switch (tex->sampler_dim) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_RECT:
      break;
   default:
      return false;
   }
   return nir_tex_instr_src_index(tex, nir_tex_src_offset) == -1 &&
          nir_tex_instr_src_index(tex, nir_tex_src_coord) != -1;
}

/* Builds `textureSize(tex, 0)` for the same texture binding as `tex`. */
static nir_def *
terakan_nir_tex_size(nir_builder * const b, nir_tex_instr const * const tex,
                     unsigned const num_components)
{
   int const texture_offset_src_index =
      nir_tex_instr_src_index(tex, nir_tex_src_texture_offset);
   unsigned const src_count = texture_offset_src_index != -1 ? 2 : 1;

   nir_tex_instr * const size = nir_tex_instr_create(b->shader, src_count);
   size->op = nir_texop_txs;
   size->sampler_dim = tex->sampler_dim;
   size->is_array = false;
   size->dest_type = nir_type_int32;
   size->texture_index = tex->texture_index;
   size->sampler_index = tex->sampler_index;
   size->src[0].src_type = nir_tex_src_lod;
   size->src[0].src = nir_src_for_ssa(nir_imm_int(b, 0));
   if (texture_offset_src_index != -1) {
      size->src[1].src_type = nir_tex_src_texture_offset;
      size->src[1].src = nir_src_for_ssa(tex->src[texture_offset_src_index].src.ssa);
   }
   nir_def_init(&size->instr, &size->def, num_components, 32);
   nir_builder_instr_insert(b, &size->instr);
   return &size->def;
}

struct terakan_nir_lower_unnormalized_coordinates_state {
   struct terakan_shader_sqk_usage * sqk_usage;
   uint32_t * driver_push_constants_used;
};

static nir_def *
terakan_nir_load_sampler_unnormalized_mask(
   nir_builder * const b,
   struct terakan_nir_lower_unnormalized_coordinates_state * const state)
{
   *state->driver_push_constants_used |=
      BITFIELD_BIT(TERAKAN_PUSH_CONSTANTS_DRIVER_INDEX_SAMPLER_UNNORMALIZED);
   uint32_t const mask_offset =
      (uint32_t)(offsetof(struct terakan_push_constants_driver, sampler_unnormalized) +
                 sizeof(uint32_t) * (unsigned)b->shader->info.stage);
   state->sqk_usage->kcache |= BITFIELD_BIT(TERAKAN_KCACHE_BUFFER_PUSH_CONSTANTS);
   return nir_load_kcache_r600(
      b, 1, 32, nir_imm_zero(b, 1, 32),
      .access = ACCESS_CAN_REORDER,
      .id_base = TERAKAN_KCACHE_BUFFER_PUSH_CONSTANTS,
      .base = mask_offset >> 4,
      .component = (mask_offset >> 2) & 3);
}

static void
terakan_nir_lower_unnormalized_coordinates_instr_dynamic(
   nir_builder * const b, nir_tex_instr * const tex,
   struct terakan_nir_lower_unnormalized_coordinates_state * const state)
{
   int const coord_src_index = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   nir_def * const coord = tex->src[coord_src_index].src.ssa;

   b->cursor = nir_before_instr(&tex->instr);

   nir_def * const mask = terakan_nir_load_sampler_unnormalized_mask(b, state);

   int const sampler_offset_src_index =
      nir_tex_instr_src_index(tex, nir_tex_src_sampler_offset);
   nir_def * sampler_slot = nir_imm_int(b, tex->sampler_index);
   if (sampler_offset_src_index != -1) {
      sampler_slot = nir_iadd(b, sampler_slot, tex->src[sampler_offset_src_index].src.ssa);
   }

   nir_def * const is_unnormalized =
      nir_i2b(b, nir_iand_imm(b, nir_ushr(b, mask, sampler_slot), 1));

   nir_push_if(b, is_unnormalized);
   nir_def * const size = terakan_nir_tex_size(b, tex, coord->num_components);
   nir_def * const normalized = nir_fmul(b, coord, nir_frcp(b, nir_i2f32(b, size)));
   nir_pop_if(b, NULL);

   nir_src_rewrite(&tex->src[coord_src_index].src, nir_if_phi(b, normalized, coord));
}

struct terakan_nir_unnorm_hoisted_key {
   unsigned texture_index;
   unsigned sampler_index;
   enum glsl_sampler_dim sampler_dim;
   unsigned num_components;
   nir_def * scale;
};

bool
terakan_nir_lower_unnormalized_coordinates(
   nir_shader * const shader, struct terakan_shader_sqk_usage * const sqk_usage_accum,
   uint32_t * const driver_push_constants_used_accum)
{
   struct terakan_nir_lower_unnormalized_coordinates_state state = {
      .sqk_usage = sqk_usage_accum,
      .driver_push_constants_used = driver_push_constants_used_accum,
   };

   bool progress = false;
   nir_foreach_function_impl (impl, shader) {
      struct util_dynarray static_instructions;
      struct util_dynarray dynamic_instructions;
      util_dynarray_init(&static_instructions, NULL);
      util_dynarray_init(&dynamic_instructions, NULL);

      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_tex) {
               continue;
            }
            nir_tex_instr * const tex = nir_instr_as_tex(instr);
            if (!terakan_nir_tex_may_be_unnormalized(tex)) {
               continue;
            }
            if (nir_tex_instr_src_index(tex, nir_tex_src_texture_offset) == -1 &&
                nir_tex_instr_src_index(tex, nir_tex_src_sampler_offset) == -1) {
               util_dynarray_append(&static_instructions, nir_tex_instr *, tex);
            } else {
               util_dynarray_append(&dynamic_instructions, nir_tex_instr *, tex);
            }
         }
      }

      if (static_instructions.size != 0 || dynamic_instructions.size != 0) {
         nir_builder b = nir_builder_create(impl);

         /* Hoist the unnormalized-sampler branch and textureSize query to the function entry block
          * once per unique (texture, sampler, dim, components) tuple so multi-tap txl/txd shaders
          * (SSAO, shadow PCF, blur) do not emit per-tap ALU_PUSH_BEFORE/JUMP/GET_RESINFO blocks
          * that shatter TEX clause batching and bloat bytecode.
          */
         if (static_instructions.size != 0) {
            struct util_dynarray hoisted;
            util_dynarray_init(&hoisted, NULL);

            b.cursor = nir_before_impl(impl);
            nir_def * const mask = terakan_nir_load_sampler_unnormalized_mask(&b, &state);
            nir_cursor hoist_cursor = nir_after_instr(mask->parent_instr);

            util_dynarray_foreach (&static_instructions, nir_tex_instr *, tex_ptr) {
               nir_tex_instr * const tex = *tex_ptr;
               int const coord_src_index = nir_tex_instr_src_index(tex, nir_tex_src_coord);
               nir_def * const coord = tex->src[coord_src_index].src.ssa;
               unsigned const num_components = coord->num_components;

               nir_def * scale = NULL;
               util_dynarray_foreach (&hoisted, struct terakan_nir_unnorm_hoisted_key, entry) {
                  if (entry->texture_index == tex->texture_index &&
                      entry->sampler_index == tex->sampler_index &&
                      entry->sampler_dim == tex->sampler_dim &&
                      entry->num_components == num_components) {
                     scale = entry->scale;
                     break;
                  }
               }

               if (scale == NULL) {
                  b.cursor = hoist_cursor;
                  nir_def * const is_unnormalized =
                     nir_i2b(&b, nir_iand_imm(&b, mask, BITFIELD_BIT(tex->sampler_index)));
                  nir_push_if(&b, is_unnormalized);
                  nir_def * const size = terakan_nir_tex_size(&b, tex, num_components);
                  nir_def * const inv_size = nir_frcp(&b, nir_i2f32(&b, size));
                  nir_push_else(&b, NULL);
                  nir_def * ones_comps[4];
                  for (unsigned c = 0; c < num_components; ++c) {
                     ones_comps[c] = nir_imm_float(&b, 1.0f);
                  }
                  nir_def * const ones = nir_vec(&b, ones_comps, num_components);
                  nir_pop_if(&b, NULL);
                  scale = nir_if_phi(&b, inv_size, ones);
                  hoist_cursor = nir_after_instr(scale->parent_instr);

                  struct terakan_nir_unnorm_hoisted_key entry = {
                     .texture_index = tex->texture_index,
                     .sampler_index = tex->sampler_index,
                     .sampler_dim = tex->sampler_dim,
                     .num_components = num_components,
                     .scale = scale,
                  };
                  util_dynarray_append(&hoisted, struct terakan_nir_unnorm_hoisted_key, entry);
               }

               b.cursor = nir_before_instr(&tex->instr);
               nir_src_rewrite(&tex->src[coord_src_index].src, nir_fmul(&b, coord, scale));
            }

            util_dynarray_fini(&hoisted);
         }

         util_dynarray_foreach (&dynamic_instructions, nir_tex_instr *, tex) {
            terakan_nir_lower_unnormalized_coordinates_instr_dynamic(&b, *tex, &state);
         }

         progress = true;
         nir_progress(true, impl, nir_metadata_none);
      } else {
         nir_progress(false, impl, nir_metadata_all);
      }

      util_dynarray_fini(&static_instructions);
      util_dynarray_fini(&dynamic_instructions);
   }
   return progress;
}
