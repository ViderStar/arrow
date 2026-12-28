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
#include <vector>

#include <gmock/gmock-matchers.h>
#include <gtest/gtest.h>

#include "arrow/compute/api.h"
#include "arrow/compute/kernels/test_util_internal.h"
#include "arrow/testing/gtest_util.h"
#include "arrow/util/thread_pool.h"

namespace arrow {

using internal::checked_cast;
using internal::ThreadPool;

namespace compute {

namespace {

void TestRandomWithOptions(int64_t length, const RandomOptions& random_options) {
  ExecBatch input({}, length);
  ASSERT_OK_AND_ASSIGN(Datum result, CallFunction("random", input, &random_options));
  const auto result_array = result.make_array();
  ValidateOutput(*result_array);
  ASSERT_EQ(result_array->length(), length);
  ASSERT_EQ(result_array->null_count(), 0);
  AssertTypeEqual(result_array->type(), float64());

  if (length > 0) {
    // verify E(X), E(X^2) is near theory
    double sum = 0, square_sum = 0;
    const double* values = result_array->data()->GetValues<double>(1);
    for (int64_t i = 0; i < length; ++i) {
      const double value = values[i];
      ASSERT_GE(value, 0);
      ASSERT_LT(value, 1);
      sum += value;
      square_sum += value * value;
    }
    const double E_X = 0.5;
    const double E_X2 = 1.0 / 12 + E_X * E_X;
    ASSERT_NEAR(sum / length, E_X, E_X * 0.02);
    ASSERT_NEAR(square_sum / length, E_X2, E_X2 * 0.02);
  }
}

}  // namespace

TEST(TestRandom, Seed) {
  const int kCount = 100000;
  auto random_options = RandomOptions::FromSeed(/*seed=*/0);
  TestRandomWithOptions(kCount, random_options);
}

TEST(TestRandom, SystemRandom) {
  const int kCount = 100000;
  auto random_options = RandomOptions::FromSystemRandom();
  TestRandomWithOptions(kCount, random_options);
}

TEST(TestRandom, SeedIsDeterministic) {
  const int kCount = 100;
  auto random_options = RandomOptions::FromSeed(/*seed=*/0);

  ExecBatch input({}, kCount);
  ASSERT_OK_AND_ASSIGN(Datum first_call, CallFunction("random", input, &random_options));
  ASSERT_OK_AND_ASSIGN(Datum second_call, CallFunction("random", input, &random_options));
  AssertDatumsEqual(first_call, second_call);
}

TEST(TestRandom, SystemRandomDifferentResultsSingleThreaded) {
  const int kCount = 100;
  auto random_options = RandomOptions::FromSystemRandom();
  ExecBatch input({}, kCount);
  ASSERT_OK_AND_ASSIGN(Datum first_datum, CallFunction("random", input, &random_options));
  ASSERT_OK_AND_ASSIGN(Datum second_datum,
                       CallFunction("random", input, &random_options));
  ASSERT_FALSE(first_datum.Equals(second_datum));
}

TEST(TestRandom, SystemRandomDifferentResultsMultiThreaded) {
  const int kCount = 100;
  const int kThreadCount = 8;
  const int kCallCount = 200;

  ASSERT_OK_AND_ASSIGN(auto pool, ThreadPool::Make(kThreadCount));

  auto random_options = RandomOptions::FromSystemRandom();
  ExecBatch input({}, kCount);
  std::vector<Future<Datum>> futures;

  for (int i = 0; i < kCallCount; ++i) {
    futures.push_back(DeferNotOk(
        pool->Submit([&]() { return CallFunction("random", input, &random_options); })));
  }
  std::vector<Datum> call_results(kCallCount);
  for (int i = 0; i < kCallCount; ++i) {
    ASSERT_OK_AND_ASSIGN(call_results[i], futures[i].result());
  }
  for (int i = 0; i < kThreadCount - 1; ++i) {
    for (int j = i + 1; j < kThreadCount; ++j) {
      ASSERT_FALSE(call_results[i].Equals(call_results[j]));
    }
  }
}

TEST(TestRandom, ZeroLength) {
  auto random_options = RandomOptions::FromSystemRandom();
  TestRandomWithOptions(0, random_options);
}

namespace {

Result<std::shared_ptr<Array>> SampleIndices(int64_t length,
                                             const SampleIndicesOptions& options,
                                             ExecContext* ctx = nullptr) {
  ExecBatch input({}, length);
  ARROW_ASSIGN_OR_RAISE(Datum result,
                        CallFunction("sample_indices", input, &options, ctx));
  auto array = result.make_array();
  RETURN_NOT_OK(array->ValidateFull());
  return array;
}

std::vector<uint64_t> IndexValues(const Array& array) {
  const auto& indices = checked_cast<const UInt64Array&>(array);
  return {indices.raw_values(), indices.raw_values() + indices.length()};
}

SampleIndicesOptions SeededSample(int64_t population_size, bool replace,
                                  uint64_t seed = 42) {
  return SampleIndicesOptions(population_size, replace, RandomOptions::Seed, seed);
}

}  // namespace

TEST(TestSampleIndices, WithoutReplacement) {
  ASSERT_OK_AND_ASSIGN(auto permutation,
                       SampleIndices(1000, SeededSample(1000, /*replace=*/false)));
  auto sorted = IndexValues(*permutation);
  ASSERT_FALSE(std::is_sorted(sorted.begin(), sorted.end()));
  std::sort(sorted.begin(), sorted.end());
  for (uint64_t i = 0; i < 1000; ++i) {
    ASSERT_EQ(sorted[i], i);
  }

  // A smaller sample with the same seed is a prefix of the permutation
  ASSERT_OK_AND_ASSIGN(auto sample,
                       SampleIndices(100, SeededSample(1000, /*replace=*/false)));
  AssertArraysEqual(*permutation->Slice(0, 100), *sample);

  // The kernel changes algorithm at population / length = 8, not its output
  ASSERT_OK_AND_ASSIGN(permutation,
                       SampleIndices(800, SeededSample(800, /*replace=*/false)));
  for (int64_t length : {99, 100, 101, 114, 799}) {
    ARROW_SCOPED_TRACE(length);
    ASSERT_OK_AND_ASSIGN(sample,
                         SampleIndices(length, SeededSample(800, /*replace=*/false)));
    AssertArraysEqual(*permutation->Slice(0, length), *sample);
  }

  // Few samples of this size have collisions, so that one seed is not enough to test
  // the hash map
  for (uint64_t seed = 0; seed < 100; ++seed) {
    ARROW_SCOPED_TRACE(seed);
    ASSERT_OK_AND_ASSIGN(permutation,
                         SampleIndices(800, SeededSample(800, /*replace=*/false, seed)));
    ASSERT_OK_AND_ASSIGN(sample,
                         SampleIndices(100, SeededSample(800, /*replace=*/false, seed)));
    AssertArraysEqual(*permutation->Slice(0, 100), *sample);
  }

  // A population much larger than the memory available
  const int64_t huge = std::numeric_limits<int64_t>::max();
  ASSERT_OK_AND_ASSIGN(sample, SampleIndices(100, SeededSample(huge, /*replace=*/false)));
  auto values = IndexValues(*sample);
  std::sort(values.begin(), values.end());
  ASSERT_EQ(std::adjacent_find(values.begin(), values.end()), values.end());
  ASSERT_LT(values.back(), static_cast<uint64_t>(huge));
}

TEST(TestSampleIndices, SameOutputOnAllPlatforms) {
  ASSERT_OK_AND_ASSIGN(auto sample,
                       SampleIndices(5, SeededSample(100, /*replace=*/false)));
  AssertArraysEqual(*ArrayFromJSON(uint64(), "[86, 38, 68, 87, 41]"), *sample);
  ASSERT_OK_AND_ASSIGN(sample, SampleIndices(5, SeededSample(3, /*replace=*/true)));
  AssertArraysEqual(*ArrayFromJSON(uint64(), "[2, 1, 1, 0, 1]"), *sample);
}

TEST(TestSampleIndices, Uniform) {
  // Chi-square goodness of fit with 9 degrees of freedom: 27.88 is the critical
  // value for p = 0.001. The seeds are fixed, so the outcome is deterministic.
  auto check = [](const std::vector<int64_t>& counts, int64_t total) {
    const double expected = static_cast<double>(total) / counts.size();
    double chi_square = 0;
    for (int64_t count : counts) {
      chi_square += (count - expected) * (count - expected) / expected;
    }
    ASSERT_LT(chi_square, 27.88);
  };

  ASSERT_OK_AND_ASSIGN(auto sample,
                       SampleIndices(100000, SeededSample(10, /*replace=*/true)));
  std::vector<int64_t> counts(10);
  for (uint64_t index : IndexValues(*sample)) {
    ASSERT_LT(index, 10);
    ++counts[index];
  }
  check(counts, 100000);

  // Without replacement, both the first and the second draw are uniform
  std::vector<int64_t> first(10), second(10);
  for (uint64_t seed = 0; seed < 10000; ++seed) {
    ASSERT_OK_AND_ASSIGN(sample,
                         SampleIndices(2, SeededSample(10, /*replace=*/false, seed)));
    auto values = IndexValues(*sample);
    ASSERT_NE(values[0], values[1]);
    ++first[values[0]];
    ++second[values[1]];
  }
  check(first, 10000);
  check(second, 10000);
}

TEST(TestSampleIndices, SystemRandom) {
  SampleIndicesOptions options(1000);
  ASSERT_OK_AND_ASSIGN(auto first, SampleIndices(100, options));
  ASSERT_OK_AND_ASSIGN(auto second, SampleIndices(100, options));
  ASSERT_FALSE(first->Equals(second));
}

TEST(TestSampleIndices, IgnoresExecChunksize) {
  ExecContext ctx;
  ctx.set_exec_chunksize(10);
  ASSERT_OK_AND_ASSIGN(auto expected,
                       SampleIndices(100, SeededSample(100, /*replace=*/false)));
  ASSERT_OK_AND_ASSIGN(auto actual,
                       SampleIndices(100, SeededSample(100, /*replace=*/false), &ctx));
  AssertArraysEqual(*expected, *actual);
}

TEST(TestSampleIndices, Empty) {
  for (bool replace : {false, true}) {
    for (int64_t population_size : {0, 10}) {
      ASSERT_OK_AND_ASSIGN(auto sample,
                           SampleIndices(0, SeededSample(population_size, replace)));
      AssertArraysEqual(*ArrayFromJSON(uint64(), "[]"), *sample);
    }
  }
}

TEST(TestSampleIndices, Errors) {
  EXPECT_RAISES_WITH_MESSAGE_THAT(Invalid,
                                  ::testing::HasSubstr("out of 10 without replacement"),
                                  SampleIndices(11, SampleIndicesOptions(10)));
  EXPECT_RAISES_WITH_MESSAGE_THAT(
      Invalid, ::testing::HasSubstr("empty population"),
      SampleIndices(1, SampleIndicesOptions(0, /*replace=*/true)));
  EXPECT_RAISES_WITH_MESSAGE_THAT(Invalid, ::testing::HasSubstr("non-negative"),
                                  SampleIndices(0, SampleIndicesOptions(-1)));
  EXPECT_RAISES_WITH_MESSAGE_THAT(Invalid, ::testing::HasSubstr("without options"),
                                  CallFunction("sample_indices", ExecBatch({}, 1)));
}

namespace {

Result<std::shared_ptr<Array>> RandomInt(int64_t length,
                                         const RandomIntOptions& options) {
  ExecBatch input({}, length);
  ARROW_ASSIGN_OR_RAISE(Datum result, CallFunction("random_int", input, &options));
  auto array = result.make_array();
  RETURN_NOT_OK(array->ValidateFull());
  return array;
}

RandomIntOptions SeededInt(const std::shared_ptr<DataType>& type, const std::string& min,
                           const std::string& max, uint64_t seed = 42) {
  return RandomIntOptions(ScalarFromJSON(type, min), ScalarFromJSON(type, max),
                          RandomOptions::Seed, seed);
}

}  // namespace

TEST(TestRandomInt, BoundsAreInclusive) {
  for (const auto& type : IntTypes()) {
    ARROW_SCOPED_TRACE(type->ToString());
    const bool is_signed = is_signed_integer(type->id());
    const std::string min = is_signed ? "-2" : "3";
    const std::string max = is_signed ? "2" : "7";
    ASSERT_OK_AND_ASSIGN(auto array, RandomInt(1000, SeededInt(type, min, max)));
    AssertTypeEqual(*type, *array->type());
    ASSERT_EQ(array->null_count(), 0);
    ASSERT_OK_AND_ASSIGN(Datum min_max, CallFunction("min_max", {array}));
    const auto& bounds = min_max.scalar_as<StructScalar>().value;
    AssertScalarsEqual(*ScalarFromJSON(type, min), *bounds[0]);
    AssertScalarsEqual(*ScalarFromJSON(type, max), *bounds[1]);

    ASSERT_OK_AND_ASSIGN(array, RandomInt(3, SeededInt(type, max, max)));
    AssertArraysEqual(*ArrayFromJSON(type, "[" + max + "," + max + "," + max + "]"),
                      *array);
  }
}

TEST(TestRandomInt, SameOutputOnAllPlatforms) {
  ASSERT_OK_AND_ASSIGN(auto array, RandomInt(5, SeededInt(int8(), "-3", "3")));
  AssertArraysEqual(*ArrayFromJSON(int8(), "[1, -1, 0, 2, -3]"), *array);

  // The full ranges of the 64-bit types
  ASSERT_OK_AND_ASSIGN(array, RandomInt(3, SeededInt(int64(), "-9223372036854775808",
                                                     "9223372036854775807")));
  AssertArraysEqual(
      *ArrayFromJSON(int64(),
                     "[-6308290835134451622, 4310385405281219909, 3949343890576853120]"),
      *array);
  ASSERT_OK_AND_ASSIGN(array,
                       RandomInt(3, SeededInt(uint64(), "0", "18446744073709551615")));
  AssertArraysEqual(
      *ArrayFromJSON(uint64(),
                     "[2915081201720324186, 13533757442135995717, 13172715927431628928]"),
      *array);
}

TEST(TestRandomInt, Uniform) {
  // A range of 3 * 2^62 values: reducing 64 random bits modulo the range would put
  // half of the values in the first third.
  ASSERT_OK_AND_ASSIGN(
      auto array, RandomInt(30000, SeededInt(uint64(), "0", "13835058055282163711")));
  const auto& values = checked_cast<const UInt64Array&>(*array);
  std::vector<int64_t> counts(3);
  for (int64_t i = 0; i < values.length(); ++i) {
    ++counts[values.Value(i) >> 62];
  }
  // Chi-square goodness of fit with 2 degrees of freedom, p = 0.001
  double chi_square = 0;
  for (int64_t count : counts) {
    chi_square += (count - 10000.0) * (count - 10000.0) / 10000.0;
  }
  ASSERT_LT(chi_square, 13.82);
}

TEST(TestRandomInt, SystemRandom) {
  RandomIntOptions options;
  ASSERT_OK_AND_ASSIGN(auto first, RandomInt(100, options));
  ASSERT_OK_AND_ASSIGN(auto second, RandomInt(100, options));
  AssertTypeEqual(*int64(), *first->type());
  ASSERT_FALSE(first->Equals(second));
}

TEST(TestRandomInt, ZeroLength) {
  ASSERT_OK_AND_ASSIGN(auto array, RandomInt(0, SeededInt(int32(), "0", "1")));
  AssertArraysEqual(*ArrayFromJSON(int32(), "[]"), *array);
}

TEST(TestRandomInt, Errors) {
  EXPECT_RAISES_WITH_MESSAGE_THAT(Invalid, ::testing::HasSubstr("greater than max"),
                                  RandomInt(1, SeededInt(int32(), "1", "0")));
  EXPECT_RAISES_WITH_MESSAGE_THAT(Invalid, ::testing::HasSubstr("non-null"),
                                  RandomInt(1, SeededInt(int32(), "null", "0")));
  EXPECT_RAISES_WITH_MESSAGE_THAT(TypeError, ::testing::HasSubstr("same integer type"),
                                  RandomInt(1, SeededInt(float64(), "0", "1")));
  EXPECT_RAISES_WITH_MESSAGE_THAT(
      TypeError, ::testing::HasSubstr("same integer type"),
      RandomInt(1, RandomIntOptions(ScalarFromJSON(int32(), "0"),
                                    ScalarFromJSON(int64(), "1"))));
  EXPECT_RAISES_WITH_MESSAGE_THAT(Invalid, ::testing::HasSubstr("without options"),
                                  CallFunction("random_int", ExecBatch({}, 1)));
}

}  // namespace compute
}  // namespace arrow
