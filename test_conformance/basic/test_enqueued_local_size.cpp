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
#include "harness/mathHelpers.h"

#include <algorithm>
#include <string>
#include <vector>

#include "testBase.h"

namespace {

const char *enqueued_local_size_code = R"(
__kernel void test_enqueued_local_size(global int *dst)
{
    if (get_local_id(0) == 0 && get_local_id(1) == 0 && get_local_id(2) == 0)
    {
        size_t g = get_group_id(0)
            + get_num_groups(0)
                * (get_group_id(1) + get_num_groups(1) * get_group_id(2));
        for (int i = 0; i < 3; i++)
        {
            dst[3 * g + i] = (int)get_enqueued_local_size(i);
        }
    }
}
)";

constexpr cl_int sentinel = -1;

struct TestEnqueuedLocalSize
{
    TestEnqueuedLocalSize(cl_device_id deviceID, cl_context context,
                          cl_command_queue queue)
        : device(deviceID), context(context), queue(queue), program(nullptr),
          kernel(nullptr), outData(nullptr)
    {}

    virtual cl_int Run() = 0;

    bool device_supports_non_uniform_work_groups()
    {
        auto version = get_device_cl_version(device);
        if (version < Version(2, 0))
        {
            return false;
        }
        if (version < Version(3, 0))
        {
            return true;
        }

        cl_bool supported = CL_FALSE;
        cl_int err =
            clGetDeviceInfo(device, CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT,
                            sizeof(supported), &supported, nullptr);
        test_error_ret(err, "clGetDeviceInfo", false);
        return supported == CL_TRUE;
    }

    cl_int SetUp()
    {
        cl_uint max_dims = 0;
        cl_int err = clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS,
                                     sizeof(max_dims), &max_dims, nullptr);
        test_error(err, "clGetDeviceInfo failed");
        if (max_dims < 3)
        {
            log_info("Device supports %u work-item dimensions, skipping\n",
                     max_dims);
            return TEST_SKIPPED_ITSELF;
        }

        std::string cl_std = "-cl-std=CL";
        cl_std +=
            (get_device_cl_version(device) >= Version(3, 0)) ? "3.0" : "2.0";
        err = create_single_kernel_helper(
            context, &program, &kernel, 1, &enqueued_local_size_code,
            "test_enqueued_local_size", cl_std.c_str());
        test_error(err, "create_single_kernel_helper failed");

        size_t kernel_wgs = 0;
        err =
            clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_WORK_GROUP_SIZE,
                                     sizeof(kernel_wgs), &kernel_wgs, nullptr);
        test_error(err, "clGetKernelWorkGroupInfo failed");

        std::vector<size_t> max_item_sizes(max_dims);
        err = clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_SIZES,
                              max_dims * sizeof(size_t), max_item_sizes.data(),
                              nullptr);
        test_error(err, "clGetDeviceInfo failed");

        const size_t target[3] = { 7, 5, 3 };
        size_t remains = kernel_wgs;
        for (int d = 0; d < 3; d++)
        {
            local[d] = std::min({ target[d], max_item_sizes[d], remains });
            remains /= local[d];
        }
        log_info("Local work size: %zu x %zu x %zu\n", local[0], local[1],
                 local[2]);
        return CL_SUCCESS;
    }

    cl_int RunAndVerify(cl_uint work_dim, const size_t global[3])
    {
        size_t num_groups[3] = { 1, 1, 1 };
        for (cl_uint d = 0; d < work_dim; d++)
        {
            num_groups[d] = div_round_up(global[d], local[d]);
        }
        const size_t total_groups =
            num_groups[0] * num_groups[1] * num_groups[2];
        const size_t buffer_size = 3 * total_groups * sizeof(cl_int);

        cl_int err;
        outData = clCreateBuffer(context, CL_MEM_READ_WRITE, buffer_size,
                                 nullptr, &err);
        test_error(err, "clCreateBuffer failed");

        err = clEnqueueFillBuffer(queue, outData, &sentinel, sizeof(sentinel),
                                  0, buffer_size, 0, nullptr, nullptr);
        test_error(err, "clEnqueueFillBuffer failed");

        err = clSetKernelArg(kernel, 0, sizeof(outData), &outData);
        test_error(err, "clSetKernelArg failed");

        err = clEnqueueNDRangeKernel(queue, kernel, work_dim, nullptr, global,
                                     local, 0, nullptr, nullptr);
        test_error(err, "clEnqueueNDRangeKernel failed");

        std::vector<cl_int> result(3 * total_groups);
        err = clEnqueueReadBuffer(queue, outData, CL_TRUE, 0, buffer_size,
                                  result.data(), 0, nullptr, nullptr);
        test_error(err, "clEnqueueReadBuffer failed");

        for (size_t g = 0; g < total_groups; g++)
        {
            for (cl_uint i = 0; i < 3; i++)
            {
                const size_t expected = (i < work_dim) ? local[i] : 1;
                if (result[3 * g + i] != static_cast<cl_int>(expected))
                {
                    log_error("work_dim %u, global %zu x %zu x %zu, local %zu "
                              "x %zu x %zu: group %zu, "
                              "get_enqueued_local_size(%u) returned %d, "
                              "expected %zu\n",
                              work_dim, global[0], global[1], global[2],
                              local[0], local[1], local[2], g, i,
                              result[3 * g + i], expected);
                    return TEST_FAIL;
                }
            }
        }
        return TEST_PASS;
    }

    cl_device_id device;
    cl_context context;
    cl_command_queue queue;
    clProgramWrapper program;
    clKernelWrapper kernel;
    clMemWrapper outData;

    size_t local[3];
};

struct TestEnqueuedLocalSizeUniform : public TestEnqueuedLocalSize
{
    using TestEnqueuedLocalSize::TestEnqueuedLocalSize;

    cl_int Run() override
    {
        cl_int err = SetUp();
        test_error(err, "TestEnqueuedLocalSizeUniform::SetUp failed");

        for (cl_uint work_dim = 1; work_dim <= 3; work_dim++)
        {
            size_t global[3] = { 1, 1, 1 };
            for (cl_uint d = 0; d < work_dim; d++) global[d] = 2 * local[d];

            err = RunAndVerify(work_dim, global);
            if (err != TEST_PASS) return err;
        }
        return TEST_PASS;
    }
};

struct TestEnqueuedLocalSizeNonUniform : public TestEnqueuedLocalSize
{
    using TestEnqueuedLocalSize::TestEnqueuedLocalSize;

    cl_int Run() override
    {
        if (!device_supports_non_uniform_work_groups())
        {
            log_info("Non-uniform work-groups not supported, skipping\n");
            return TEST_SKIPPED_ITSELF;
        }

        cl_int err = SetUp();
        test_error_ret(err, "TestEnqueuedLocalSizeNonUniform::SetUp failed",
                       TEST_FAIL);

        for (cl_uint work_dim = 1; work_dim <= 3; work_dim++)
        {
            // NonUniform in one dimension
            for (cl_uint r = 0; r < work_dim; r++)
            {
                if (local[r] <= 2)
                {
                    log_info("Local size in dimension %u is %zu, skipping\n", r,
                             local[r]);
                    continue;
                }

                size_t global[3] = { 1, 1, 1 };
                for (cl_uint d = 0; d < work_dim; d++) global[d] = 2 * local[d];
                global[r] += 2;

                err = RunAndVerify(work_dim, global);
                test_error_ret(
                    err,
                    "TestEnqueuedLocalSizeNonUniform::RunAndVerify failed",
                    TEST_FAIL);
            }

            // NonUniform in all dimensions
            if (work_dim > 1)
            {
                size_t global[3] = { 1, 1, 1 };
                bool all_reducible = true;
                for (cl_uint d = 0; d < work_dim; d++)
                {
                    if (local[d] <= 2) all_reducible = false;
                    global[d] = 2 * local[d] + 2;
                }
                if (!all_reducible) continue;

                err = RunAndVerify(work_dim, global);
                test_error_ret(
                    err,
                    "TestEnqueuedLocalSizeNonUniform::RunAndVerify failed",
                    TEST_FAIL);
            }
        }
        return TEST_PASS;
    }
};

struct TestEnqueuedLocalSizeNonUniformOnly : public TestEnqueuedLocalSize
{
    using TestEnqueuedLocalSize::TestEnqueuedLocalSize;

    cl_int Run() override
    {
        if (!device_supports_non_uniform_work_groups())
        {
            log_info("Non-uniform work-groups not supported, skipping\n");
            return TEST_SKIPPED_ITSELF;
        }

        cl_int err = SetUp();
        test_error_ret(err,
                       "TestEnqueuedLocalSizeNonUniformOnly::SetUp failed\n",
                       TEST_FAIL);

        for (cl_uint work_dim = 1; work_dim <= 3; work_dim++)
        {
            // global < local work size in one dimension
            for (cl_uint r = 0; r < work_dim; r++)
            {
                if (local[r] <= 2)
                {
                    log_info("Local size in dimension %u is %zu, skipping", r,
                             local[r]);
                    continue;
                }

                size_t global[3] = { 1, 1, 1 };
                for (cl_uint d = 0; d < work_dim; d++) global[d] = 2 * local[d];
                global[r] = local[r] - 1;

                err = RunAndVerify(work_dim, global);
                test_error_ret(err,
                               "TestEnqueuedLocalSizeNonUniformOnly::"
                               "RunAndVerify failed",
                               TEST_FAIL);
            }

            // global < local work size in all dimensions
            if (work_dim > 1) // work_dim==1 already handled
            {
                size_t global[3] = { 1, 1, 1 };
                bool all_reducible = true;
                for (cl_uint d = 0; d < work_dim; d++)
                {
                    if (local[d] <= 2) all_reducible = false;
                    global[d] = local[d] - 1;
                }
                if (!all_reducible) continue;

                err = RunAndVerify(work_dim, global);
                test_error_ret(err,
                               "TestEnqueuedLocalSizeNonUniformOnly::"
                               "RunAndVerify failed",
                               TEST_FAIL);
            }
        }
        return TEST_PASS;
    }
};

} // anonymous namespace

REGISTER_TEST_VERSION(enqueued_local_size_uniform, Version(2, 0))
{
    TestEnqueuedLocalSizeUniform test(device, context, queue);
    return test.Run();
}

REGISTER_TEST_VERSION(enqueued_local_size_non_uniform, Version(2, 0))
{
    TestEnqueuedLocalSizeNonUniform test(device, context, queue);
    return test.Run();
}

REGISTER_TEST_VERSION(enqueued_local_size_non_uniform_only, Version(2, 0))
{
    TestEnqueuedLocalSizeNonUniformOnly test(device, context, queue);
    return test.Run();
}
