//
// Copyright (c) 2023 The Khronos Group Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
#include "harness/compat.h"
#include "harness/deviceInfo.h"
#include "harness/kernelHelpers.h"
#include "harness/testHarness.h"

#include <CL/cl_half.h>
#include <cstring>
#include <initializer_list>
#include <string>
#include "testBase.h"

cl_half_rounding_mode halfRoundingMode = CL_HALF_RTE;
std::vector<ExplicitType> gVecType;
std::vector<unsigned int> gVecSizes;
std::vector<unsigned int> gStrides;

test_status InitCL(cl_device_id device)
{
    if (is_extension_available(device, "cl_khr_fp16"))
    {
        const cl_device_fp_config fpConfigHalf =
            get_default_rounding_mode(device, CL_DEVICE_HALF_FP_CONFIG);
        if ((fpConfigHalf & CL_FP_ROUND_TO_NEAREST) != 0)
        {
            halfRoundingMode = CL_HALF_RTE;
        }
        else if ((fpConfigHalf & CL_FP_ROUND_TO_ZERO) != 0)
        {
            halfRoundingMode = CL_HALF_RTZ;
        }
        else
        {
            log_error("Error while acquiring half rounding mode\n");
            return TEST_FAIL;
        }
    }

    return TEST_PASS;
}

// Consume `arg` if it names one of the data types tested by the async copy,
// prefetch and async strided copy tests.
static bool parseDataType(const char *arg)
{
    static const ExplicitType dataTypes[] = { kChar,  kUChar, kShort, kUShort,
                                              kInt,   kUInt,  kLong,  kULong,
                                              kFloat, kHalf,  kDouble };
    for (ExplicitType type : dataTypes)
    {
        if (strcmp(arg, get_explicit_type_name(type)) == 0)
        {
            gVecType.push_back(type);
            return true;
        }
    }
    return false;
}

// Consume `arg` if it is `prefix` followed by one of the `allowed` values,
// e.g. "v4" for vector size 4 or "s3" for stride 3.
static bool parsePrefixedValue(const char *arg, char prefix,
                               std::initializer_list<unsigned int> allowed,
                               std::vector<unsigned int> &values)
{
    if (arg[0] != prefix) return false;
    for (unsigned int value : allowed)
    {
        if (std::to_string(value) == arg + 1)
        {
            values.push_back(value);
            return true;
        }
    }
    return false;
}

static test_status parseArgs(int &argc, const char *argv[],
                             std::vector<std::string> &removed_args,
                             std::string &help_description)
{
    std::vector<const char *> kept_args;

    help_description =
        R"(        Additional options for the following test cases:
          async_copy_global_to_local
          async_copy_local_to_global
          prefetch
          async_strided_copy_global_to_local
          async_strided_copy_local_to_global

        [v1|v2|v3|v4|v8|v16] - specify vector size used in test.
        [char|uchar|short|ushort|int|uint|long|ulong|float|half|double]
                             - specify data type used in test.

        In addition, for async_strided_copy_global_to_local and
        async_strided_copy_local_to_global:
        [s1|s3|s4|s5]        - specify stride size used in test.

        Examples of usage:
          test_basic async_copy_local_to_global float v4
          test_basic prefetch int uint v2
          test_basic async_strided_copy_global_to_local uchar s4 v1
          test_basic async_strided_copy_local_to_global char s3 s5 v4 v8

        Notes:
          All options are optional and can be combined. Each one can be
          given more than once (e.g., char int, v2 v4 or s1 s3) to test
          several values. If an option is not given, all of its values
          are tested.
)";

    kept_args.push_back(argv[0]);
    // Parse arguments, consuming the data type / vector size / stride options
    // and leaving the rest (test names, device type, etc.) for the harness.
    for (int i = 1; i < argc; i++)
    {
        if (parseDataType(argv[i])
            || parsePrefixedValue(argv[i], 'v', { 1, 2, 3, 4, 8, 16 },
                                  gVecSizes)
            || parsePrefixedValue(argv[i], 's', { 1, 3, 4, 5 }, gStrides))
        {
            removed_args.push_back(argv[i]);
        }
        else
        {
            kept_args.push_back(argv[i]);
        }
    }
    update_argc_argv_from_args_list(kept_args, argc, argv);
    return TEST_PASS;
}

int main(int argc, const char *argv[])
{
    return runTestHarnessWithCheckAndParse(argc, argv, false, 0, InitCL,
                                           parseArgs);
}
