// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

#include <algorithm>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <unordered_map>
#include <utility>

#include "arrow/compute/api_scalar.h"
#include "arrow/compute/kernel.h"
#include "arrow/compute/kernels/common_internal.h"
#include "arrow/compute/registry.h"
#include "arrow/compute/registry_internal.h"
#include "arrow/scalar.h"
#include "arrow/util/logging_internal.h"
#include "arrow/util/pcg_random.h"

namespace arrow {

using internal::checked_cast;

namespace compute {
namespace internal {

namespace {

// We use the PCG64 single-stream ("oneseq") generator because:
// - we don't need multiple streams
// - we want deterministic output for a given seed (ruling out the unique-stream
//   PCG generators)
// - the PCG64 no-stream ("fast") generator produces identical outputs for seeds
//   which differ only by their 2 low bits (for example, 0, 1, 2, 3 all produce
//   the same output).

// Generates a random floating point number in range [0, 1).
double generate_uniform(random::pcg64_oneseq* rng) {
  // This equation is copied from numpy. It calculates `rng() / 2^64` and
  // the return value is strictly less than 1.
  static_assert(random::pcg64_oneseq::min() == 0ULL, "");
  static_assert(random::pcg64_oneseq::max() == ~0ULL, "");
  return ((*rng)() >> 11) * (1.0 / 9007199254740992.0);
}

using RandomState = OptionsWrapper<RandomOptions>;

random::pcg64_oneseq MakeSeedGenerator() {
  arrow_vendored::pcg_extras::seed_seq_from<std::random_device> seed_source;
  random::pcg64_oneseq seed_gen(seed_source);
  return seed_gen;
}

random::pcg64_oneseq MakeGenerator(RandomOptions::Initializer initializer,
                                   uint64_t seed) {
  static random::pcg64_oneseq seed_gen = MakeSeedGenerator();
  static std::mutex seed_gen_mutex;

  random::pcg64_oneseq gen;
  if (initializer == RandomOptions::Seed) {
    gen.seed(seed);
  } else {
    std::lock_guard<std::mutex> seed_gen_lock(seed_gen_mutex);
    gen.seed(seed_gen());
  }
  return gen;
}

Status ExecRandom(KernelContext* ctx, const ExecSpan& batch, ExecResult* out) {
  const RandomOptions& options = RandomState::Get(ctx);
  random::pcg64_oneseq gen = MakeGenerator(options.initializer, options.seed);
  double* out_values = out->array_span_mutable()->GetValues<double>(1);
  for (int64_t i = 0; i < batch.length; ++i) {
    out_values[i] = generate_uniform(&gen);
  }
  return Status::OK();
}

const FunctionDoc random_doc{
    "Generate numbers in the range [0, 1)",
    ("Generated values are uniformly-distributed, double-precision in range [0, 1).\n"
     "Algorithm and seed can be changed via RandomOptions."),
    {},
    "RandomOptions"};

struct RandomIntState : public KernelState {
  std::shared_ptr<DataType> type;
  // The bounds as 64-bit two's complement, so that all types share the arithmetic
  uint64_t min;
  uint64_t span;  // max - min
  RandomOptions::Initializer initializer;
  uint64_t seed;
};

Result<uint64_t> IntegerBits(const Scalar& scalar) {
  if (is_signed_integer(scalar.type->id())) {
    ARROW_ASSIGN_OR_RAISE(auto wide, scalar.CastTo(int64()));
    return static_cast<uint64_t>(checked_cast<const Int64Scalar&>(*wide).value);
  }
  ARROW_ASSIGN_OR_RAISE(auto wide, scalar.CastTo(uint64()));
  return checked_cast<const UInt64Scalar&>(*wide).value;
}

Result<std::unique_ptr<KernelState>> InitRandomInt(KernelContext*,
                                                   const KernelInitArgs& args) {
  if (args.options == nullptr) {
    return Status::Invalid("random_int cannot be called without options");
  }
  const auto& options = checked_cast<const RandomIntOptions&>(*args.options);
  if (!options.min || !options.max || !options.min->is_valid || !options.max->is_valid) {
    return Status::Invalid("random_int requires non-null min and max");
  }
  if (!is_integer(options.min->type->id()) ||
      !options.min->type->Equals(*options.max->type)) {
    return Status::TypeError("min and max must have the same integer type, got ",
                             options.min->type->ToString(), " and ",
                             options.max->type->ToString());
  }
  ARROW_ASSIGN_OR_RAISE(const uint64_t min, IntegerBits(*options.min));
  ARROW_ASSIGN_OR_RAISE(const uint64_t max, IntegerBits(*options.max));
  const bool ordered = is_signed_integer(options.min->type->id())
                           ? static_cast<int64_t>(min) <= static_cast<int64_t>(max)
                           : min <= max;
  if (!ordered) {
    return Status::Invalid("min must not be greater than max, got ",
                           options.min->ToString(), " and ", options.max->ToString());
  }
  auto state = std::make_unique<RandomIntState>();
  state->type = options.min->type;
  state->min = min;
  state->span = max - min;
  state->initializer = options.initializer;
  state->seed = options.seed;
  return state;
}

Result<TypeHolder> ResolveRandomIntType(KernelContext* ctx,
                                        const std::vector<TypeHolder>&) {
  return checked_cast<const RandomIntState&>(*ctx->state()).type;
}

template <typename CType>
void FillRandomInt(const RandomIntState& state, int64_t length, ArraySpan* out) {
  random::pcg64_oneseq gen = MakeGenerator(state.initializer, state.seed);
  CType* values = out->GetValues<CType>(1);
  const bool full_range = state.span == std::numeric_limits<uint64_t>::max();
  for (int64_t i = 0; i < length; ++i) {
    const uint64_t offset = full_range ? gen() : gen(state.span + 1);
    values[i] = static_cast<CType>(state.min + offset);
  }
}

Status ExecRandomInt(KernelContext* ctx, const ExecSpan& batch, ExecResult* out) {
  const auto& state = checked_cast<const RandomIntState&>(*ctx->state());
  ArraySpan* out_span = out->array_span_mutable();
  // Signed and unsigned values of the same width have the same bits
  switch (state.type->byte_width()) {
    case 1:
      FillRandomInt<uint8_t>(state, batch.length, out_span);
      break;
    case 2:
      FillRandomInt<uint16_t>(state, batch.length, out_span);
      break;
    case 4:
      FillRandomInt<uint32_t>(state, batch.length, out_span);
      break;
    default:
      FillRandomInt<uint64_t>(state, batch.length, out_span);
      break;
  }
  return Status::OK();
}

const FunctionDoc random_int_doc{
    "Generate integers in the range [min, max]",
    ("Generated values are uniformly-distributed integers. Both bounds are\n"
     "inclusive, and their type is the output type.\n"
     "Algorithm and seed can be changed via RandomIntOptions."),
    {},
    "RandomIntOptions",
    /*options_required=*/true};

using SampleIndicesState = OptionsWrapper<SampleIndicesOptions>;

// Below this population / length ratio, sampling without replacement shuffles an
// array of the whole population. An array is faster than a hash map at larger ratios
// too, but there it takes much more memory.
constexpr uint64_t kDenseSamplingRatio = 8;

// The bounded draws `gen(n)` are unbiased and, unlike the standard library
// distributions, give the same output on all platforms.
Status ExecSampleIndices(KernelContext* ctx, const ExecSpan& batch, ExecResult* out) {
  const SampleIndicesOptions& options = SampleIndicesState::Get(ctx);
  if (options.population_size < 0) {
    return Status::Invalid("population_size must be non-negative, got ",
                           options.population_size);
  }
  const auto length = static_cast<uint64_t>(batch.length);
  const auto population = static_cast<uint64_t>(options.population_size);
  if (!options.replace && length > population) {
    return Status::Invalid("Cannot sample ", length, " indices out of ", population,
                           " without replacement");
  }
  if (length > 0 && population == 0) {
    return Status::Invalid("Cannot sample from an empty population");
  }

  random::pcg64_oneseq gen = MakeGenerator(options.initializer, options.seed);
  uint64_t* indices = out->array_data()->GetMutableValues<uint64_t>(1);
  if (options.replace) {
    for (uint64_t i = 0; i < length; ++i) {
      indices[i] = gen(population);
    }
  } else if (length > 0 && population / length < kDenseSamplingRatio) {
    // Fisher-Yates shuffle of the whole population, in the output buffer if it fits
    uint64_t* shuffled = indices;
    std::shared_ptr<Buffer> scratch;
    if (length < population) {
      ARROW_ASSIGN_OR_RAISE(scratch, ctx->Allocate(population * sizeof(uint64_t)));
      shuffled = scratch->mutable_data_as<uint64_t>();
    }
    std::iota(shuffled, shuffled + population, uint64_t{0});
    for (uint64_t i = 0; i < length; ++i) {
      std::swap(shuffled[i], shuffled[i + gen(population - i)]);
    }
    if (shuffled != indices) {
      std::copy_n(shuffled, length, indices);
    }
  } else {
    // The same shuffle, storing only the positions whose value has moved, so that
    // memory is O(length). Both branches give the same output for a given seed.
    std::unordered_map<uint64_t, uint64_t> moved;
    moved.reserve(length);
    auto value_at = [&](uint64_t position) {
      auto it = moved.find(position);
      return it == moved.end() ? position : it->second;
    };
    for (uint64_t i = 0; i < length; ++i) {
      const uint64_t j = i + gen(population - i);
      indices[i] = value_at(j);
      moved[j] = value_at(i);
      moved.erase(i);
    }
  }
  return Status::OK();
}

const FunctionDoc sample_indices_doc{
    "Draw random indices from the range [0, population_size)",
    ("The indices are uniformly distributed and returned in random order,\n"
     "with or without replacement. The number of indices is the length of\n"
     "the input batch. Without replacement, drawing population_size indices\n"
     "gives a random permutation. The result can be passed to \"take\"."),
    {},
    "SampleIndicesOptions",
    /*options_required=*/true};

}  // namespace

void RegisterVectorSampleIndices(FunctionRegistry* registry) {
  auto func = std::make_shared<VectorFunction>("sample_indices", Arity::Nullary(),
                                               sample_indices_doc);
  VectorKernel kernel{{}, uint64(), ExecSampleIndices, SampleIndicesState::Init};
  kernel.null_handling = NullHandling::OUTPUT_NOT_NULL;
  kernel.mem_allocation = MemAllocation::PREALLOCATE;
  // Sampling without replacement cannot be split into independent chunks
  kernel.can_execute_chunkwise = false;
  kernel.output_chunked = false;
  DCHECK_OK(func->AddKernel(std::move(kernel)));
  DCHECK_OK(registry->AddFunction(std::move(func)));
}

void RegisterScalarRandom(FunctionRegistry* registry) {
  static auto random_options = RandomOptions::Defaults();
  auto random_func = std::make_shared<ScalarFunction>(
      "random", Arity::Nullary(), random_doc, &random_options, /*is_pure=*/false);
  ScalarKernel kernel{{}, float64(), ExecRandom, RandomState::Init};
  kernel.null_handling = NullHandling::OUTPUT_NOT_NULL;
  DCHECK_OK(random_func->AddKernel(kernel));
  DCHECK_OK(registry->AddFunction(std::move(random_func)));

  auto random_int_func = std::make_shared<ScalarFunction>(
      "random_int", Arity::Nullary(), random_int_doc, /*default_options=*/nullptr,
      /*is_pure=*/false);
  ScalarKernel int_kernel{
      {}, OutputType(ResolveRandomIntType), ExecRandomInt, InitRandomInt};
  int_kernel.null_handling = NullHandling::OUTPUT_NOT_NULL;
  DCHECK_OK(random_int_func->AddKernel(std::move(int_kernel)));
  DCHECK_OK(registry->AddFunction(std::move(random_int_func)));
}

}  // namespace internal
}  // namespace compute
}  // namespace arrow
