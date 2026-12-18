//
// Copyright (c) 2026 The Khronos Group Inc.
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
#ifndef _PIPES_COMMON_H
#define _PIPES_COMMON_H

#include "harness/deviceInfo.h"
#include "harness/featureHelpers.h"

// Sub-group pipe built-ins require cl_khr_subgroups, or OpenCL C 3.0 with
// the __opencl_c_subgroups and __opencl_c_pipes features.
inline test_status check_subgroup_pipe_support(cl_device_id device)
{
    if (is_extension_available(device, "cl_khr_subgroups")) return TEST_PASS;

    // All features are reported as unsupported for devices older than 3.0.
    OpenCLCFeatures features;
    int status_or_error = get_device_cl_c_features(device, features);
    test_error_ret(status_or_error, "get_device_cl_c_features failed",
                   TEST_FAIL);
    test_status ret = features.supports__opencl_c_subgroups
            && features.supports__opencl_c_pipes
        ? TEST_PASS
        : TEST_SKIPPED_ITSELF;

    if (ret == TEST_SKIPPED_ITSELF)
        log_info("Sub-group pipe functions are not supported on this device. "
                 "Skipping test.\n");
    return ret;
}

#endif // _PIPES_COMMON_H
