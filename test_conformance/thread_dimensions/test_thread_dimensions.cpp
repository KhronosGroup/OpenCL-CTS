//
// Copyright (c) 2017 The Khronos Group Inc.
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
#include "harness/kernelHelpers.h"
#include "harness/testHarness.h"
#include "harness/errorHelpers.h"
#include "harness/conversions.h"
#include "harness/featureHelpers.h"
#include "harness/mathHelpers.h"
#include "harness/mt19937.h"
#include "harness/parseParameters.h"
#include "harness/typeWrappers.h"

#include <stdio.h>
#include <string.h>
#include <sys/types.h>
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <cinttypes>
#include <limits>
#include <set>

#define ITERATIONS 4
#define DEBUG 0

// If the environment variable DO_NOT_LIMIT_THREAD_SIZE is not set, the test
// will limit the maximum total global dimensions tested to this value.
#define MAX_TOTAL_GLOBAL_THREADS_FOR_TEST (1 << 24)
int limit_size = 0;

extern cl_uint maxThreadDimension;
extern cl_uint bufferSize;
extern cl_uint bufferStep;

static int get_maximums(cl_kernel kernel, cl_context context,
                        size_t *max_workgroup_size_result,
                        cl_ulong *max_allcoation_result,
                        cl_ulong *max_physical_result)
{
    int err = 0;
    cl_uint i;
    cl_device_id *devices;

    // Get all the devices in the device group
    size_t num_devices_returned;
    err = clGetContextInfo(context, CL_CONTEXT_DEVICES, 0, NULL,
                           &num_devices_returned);
    if (err != CL_SUCCESS)
    {
        log_error("clGetContextInfo() failed (%d).\n", err);
        return -10;
    }
    devices = (cl_device_id *)malloc(num_devices_returned);
    err = clGetContextInfo(context, CL_CONTEXT_DEVICES, num_devices_returned,
                           devices, NULL);
    if (err != CL_SUCCESS)
    {
        log_error("clGetContextInfo() failed (%d).\n", err);
        return -10;
    }
    num_devices_returned /= sizeof(cl_device_id);
    if (num_devices_returned > 1)
        log_info("%d devices in device group.\n", (int)num_devices_returned);
    if (num_devices_returned < 1)
    {
        log_error("0 devices found for this kernel.\n");
        return -1;
    }

    // Iterate over them and find the maximum local workgroup size
    size_t max_workgroup_size = 0;
    size_t current_workgroup_size = 0;
    cl_ulong max_allocation = 0;
    cl_ulong current_allocation = 0;
    cl_ulong max_physical = 0;
    cl_ulong current_physical = 0;

    for (i = 0; i < num_devices_returned; i++)
    {
        // Max workgroup size for this kernel on this device
        err = clGetKernelWorkGroupInfo(
            kernel, devices[i], CL_KERNEL_WORK_GROUP_SIZE,
            sizeof(current_workgroup_size), &current_workgroup_size, NULL);
        if (err != CL_SUCCESS)
        {
            log_error("clGetKernelWorkGroupInfo() failed (%d) for device %d.\n",
                      err, i);
            return -10;
        }
        if (max_workgroup_size == 0)
            max_workgroup_size = current_workgroup_size;
        else if (current_workgroup_size < max_workgroup_size)
            max_workgroup_size = current_workgroup_size;

        // Get the maximum allocation size
        err = clGetDeviceInfo(devices[i], CL_DEVICE_MAX_MEM_ALLOC_SIZE,
                              sizeof(current_allocation), &current_allocation,
                              NULL);
        if (err != CL_SUCCESS)
        {
            log_error("clGetDeviceConfigInfo(CL_DEVICE_MAX_MEM_ALLOC_SIZE) "
                      "failed (%d) for device %d.\n",
                      err, i);
            return -10;
        }
        if (max_allocation == 0)
            max_allocation = current_allocation;
        else if (current_allocation < max_allocation)
            max_allocation = current_allocation;

        // Get the maximum physical size
        err =
            clGetDeviceInfo(devices[i], CL_DEVICE_GLOBAL_MEM_SIZE,
                            sizeof(current_physical), &current_physical, NULL);
        if (err != CL_SUCCESS)
        {
            log_error("clGetDeviceConfigInfo(CL_DEVICE_GLOBAL_MEM_SIZE) failed "
                      "(%d) for device %d.\n",
                      err, i);
            return -10;
        }
        if (max_physical == 0)
            max_physical = current_physical;
        else if (current_physical < max_allocation)
            max_physical = current_physical;
    }
    free(devices);

    log_info("Device maximums: max local workgroup size:%d, max allocation "
             "size: %g MB, max physical memory %gMB\n",
             (int)max_workgroup_size,
             (double)(max_allocation / 1024.0 / 1024.0),
             (double)(max_physical / 1024.0 / 1024.0));
    *max_workgroup_size_result = max_workgroup_size;
    *max_allcoation_result = max_allocation;
    *max_physical_result = max_physical;
    return 0;
}

static const char *thread_dimension_kernel_code_atomic_bitmap = R"(
__kernel void test_thread_dimension_atomic_bitmap(__global atomic_uint *dst,
          __global atomic_uint *error_buf,
          uint final_x_size, uint final_y_size, uint final_z_size,
          INDEX_T start_address, INDEX_T end_address)
{
    size_t gx = get_global_id(0);
    size_t gy = get_global_id(1);
    size_t gz = get_global_id(2);
    if (gx >= final_x_size || gy >= final_y_size || gz >= final_z_size)
    {
        uint error = 0u;
        if (gx >= final_x_size) error |= 64u;
        if (gy >= final_y_size) error |= 128u;
        if (gz >= final_z_size) error |= 256u;
        atomic_fetch_or_explicit(error_buf, error, memory_order_relaxed,
                                 memory_scope_device);
        return;
    }

    INDEX_T t_address = (INDEX_T)gz * (INDEX_T)final_y_size * (INDEX_T)final_x_size
        + (INDEX_T)gy * (INDEX_T)final_x_size + (INDEX_T)gx;
    if (t_address >= start_address && t_address < end_address)
    {
        uint offset = (uint)(t_address - start_address);
        uint word = offset >> 5;
        uint bit = 1u << (offset & 31u);
        uint old = atomic_fetch_or_explicit(&dst[word], bit,
                                            memory_order_relaxed,
                                            memory_scope_device);
        if (old & bit)
            atomic_fetch_or_explicit(error_buf, 1u, memory_order_relaxed,
                                     memory_scope_device);
    }
}
)";

static const char *thread_dimension_kernel_code_atomic = R"(
__kernel void test_thread_dimension_atomic(__global uint *dst,
          __global uint *error_buf,
          uint final_x_size, uint final_y_size, uint final_z_size,
          INDEX_T start_address, INDEX_T end_address)
{
    size_t gx = get_global_id(0);
    size_t gy = get_global_id(1);
    size_t gz = get_global_id(2);
    if (gx >= final_x_size || gy >= final_y_size || gz >= final_z_size)
    {
        uint error = 0u;
        if (gx >= final_x_size) error |= 64u;
        if (gy >= final_y_size) error |= 128u;
        if (gz >= final_z_size) error |= 256u;
        atomic_or(error_buf, error);
        return;
    }

    INDEX_T t_address = (INDEX_T)gz * (INDEX_T)final_y_size * (INDEX_T)final_x_size
        + (INDEX_T)gy * (INDEX_T)final_x_size + (INDEX_T)gx;
    if (t_address >= start_address && t_address < end_address)
    {
        atomic_add(&dst[t_address - start_address], 1u);
    }
}
)";

char *print_dimensions(char *dim_str, size_t x, size_t y, size_t z, cl_uint dim)
{
    if (dim == 1)
    {
        snprintf(dim_str, 128, "[%d]", (int)x);
    }
    else if (dim == 2)
    {
        snprintf(dim_str, 128, "[%d x %d]", (int)x, (int)y);
    }
    else if (dim == 3)
    {
        snprintf(dim_str, 128, "[%d x %d x %d]", (int)x, (int)y, (int)z);
    }
    else
    {
        snprintf(dim_str, 128, "INVALID DIM: %d", dim);
    }
    return dim_str;
}

char *print_dimensions2(char *dim_str2, size_t x, size_t y, size_t z,
                        cl_uint dim)
{
    if (dim == 1)
    {
        snprintf(dim_str2, 128, "[%d]", (int)x);
    }
    else if (dim == 2)
    {
        snprintf(dim_str2, 128, "[%d x %d]", (int)x, (int)y);
    }
    else if (dim == 3)
    {
        snprintf(dim_str2, 128, "[%d x %d x %d]", (int)x, (int)y, (int)z);
    }
    else
    {
        snprintf(dim_str2, 128, "INVALID DIM: %d", dim);
    }
    return dim_str2;
}


/*
 This tests thread dimensions by executing a kernel across a range of
 dimensions. Each kernel instance does an atomic write into a specific location
 in a buffer to ensure that the correct dimensions are run. To handle large
 dimensions, the kernel masks its execution region internally. This allows a
 small (128MB) buffer to be used for very large executions by running the kernel
 multiple times.
 */
int run_test(cl_context context, cl_command_queue queue, cl_kernel kernel,
             cl_mem array, cl_mem error_buf, cl_uint memory_size,
             cl_uint dimensions, cl_uint final_x_size, cl_uint final_y_size,
             cl_uint final_z_size, cl_uint local_x_size, cl_uint local_y_size,
             cl_uint local_z_size, int explict_local, bool use_bitmap,
             bool use_64bit_index)
{
    cl_uint errors = 0;
    size_t global_size[3], local_size[3];
    global_size[0] = final_x_size;
    local_size[0] = local_x_size;
    global_size[1] = final_y_size;
    local_size[1] = local_y_size;
    global_size[2] = final_z_size;
    local_size[2] = local_z_size;

    char dim_str[128];
    char dim_str2[128];

    const cl_ulong threads_per_word = use_bitmap ? 32ULL : 1ULL;
    cl_ulong total_threads = (cl_ulong)final_x_size * (cl_ulong)final_y_size
        * (cl_ulong)final_z_size;
    cl_ulong max_chunk_threads =
        (cl_ulong)(memory_size / sizeof(cl_uint)) * threads_per_word;
    double required_mb = (double)div_round_up(total_threads, threads_per_word)
        * (double)sizeof(cl_uint) / (1024.0 * 1024.0);

    cl_ulong number_of_iterations_required =
        div_round_up(total_threads, max_chunk_threads);
    log_info("\t\tTest requires %gMB (%" PRIu64 " test iterations using an "
             "allocation of %gMB).\n",
             required_mb, number_of_iterations_required,
             (double)memory_size / (1024.0 * 1024.0));

    cl_ulong start_valid_index = 0;
    while (start_valid_index < total_threads)
    {
        cl_ulong end_valid_index = start_valid_index
            + std::min(total_threads - start_valid_index, max_chunk_threads);
        cl_ulong chunk_threads = end_valid_index - start_valid_index;
        cl_uint full_words = (cl_uint)(chunk_threads / threads_per_word);
        cl_uint rem_bits = use_bitmap ? (cl_uint)(chunk_threads & 31ULL) : 0u;
        size_t chunk_bytes =
            (size_t)(full_words + (rem_bits ? 1u : 0u)) * sizeof(cl_uint);

        int err;
        const cl_uint fill_pattern = 0u;
        err = clEnqueueFillBuffer(queue, array, &fill_pattern,
                                  sizeof(fill_pattern), 0, chunk_bytes, 0, NULL,
                                  NULL);
        if (err != CL_SUCCESS)
        {
            print_error(err, "Failed to set fill buffer.");
            return -3;
        }
        err = clEnqueueFillBuffer(queue, error_buf, &fill_pattern,
                                  sizeof(fill_pattern), 0, sizeof(cl_uint), 0,
                                  NULL, NULL);
        if (err != CL_SUCCESS)
        {
            print_error(err, "Failed to fill error buffer.");
            return -3;
        }

        cl_uint start_valid_index_int = (cl_uint)start_valid_index;
        cl_uint end_valid_index_int = (cl_uint)end_valid_index;

        // Set the arguments
        cl_uint arg = 0;
        err = clSetKernelArg(kernel, arg++, sizeof(array), &array);
        err |= clSetKernelArg(kernel, arg++, sizeof(error_buf), &error_buf);
        err |=
            clSetKernelArg(kernel, arg++, sizeof(final_x_size), &final_x_size);
        err |=
            clSetKernelArg(kernel, arg++, sizeof(final_y_size), &final_y_size);
        err |=
            clSetKernelArg(kernel, arg++, sizeof(final_z_size), &final_z_size);
        if (use_64bit_index)
        {
            err |= clSetKernelArg(kernel, arg++, sizeof(start_valid_index),
                                  &start_valid_index);
            err |= clSetKernelArg(kernel, arg++, sizeof(end_valid_index),
                                  &end_valid_index);
        }
        else
        {
            err |= clSetKernelArg(kernel, arg++, sizeof(start_valid_index_int),
                                  &start_valid_index_int);
            err |= clSetKernelArg(kernel, arg++, sizeof(end_valid_index_int),
                                  &end_valid_index_int);
        }

        if (err != CL_SUCCESS)
        {
            print_error(err, "Failed to set arguments.");
            return -3;
        }


        // Execute the kernel
        if (explict_local == 0)
        {
            err = clEnqueueNDRangeKernel(queue, kernel, dimensions, NULL,
                                         global_size, NULL, 0, NULL, NULL);
            if (DEBUG)
                log_info(
                    "\t\t\tExecuting kernel with global %s, NULL local, "
                    "%d dim, start index %" PRIu64 ", end index %" PRIu64 ".\n",
                    print_dimensions(dim_str, global_size[0], global_size[1],
                                     global_size[2], dimensions),
                    dimensions, start_valid_index, end_valid_index);
        }
        else
        {
            err =
                clEnqueueNDRangeKernel(queue, kernel, dimensions, NULL,
                                       global_size, local_size, 0, NULL, NULL);
            if (DEBUG)
                log_info(
                    "\t\t\tExecuting kernel with global %s, local %s, %d "
                    "dim, start index %" PRIu64 ", end index %" PRIu64 ".\n",
                    print_dimensions(dim_str, global_size[0], global_size[1],
                                     global_size[2], dimensions),
                    print_dimensions2(dim_str2, local_size[0], local_size[1],
                                      local_size[2], dimensions),
                    dimensions, start_valid_index, end_valid_index);
        }
        if (err == CL_OUT_OF_RESOURCES)
        {
            log_info(
                "WARNING: kernel reported CL_OUT_OF_RESOURCES, indicating the "
                "global dimensions are too large. Skipping this size.\n");
            return 0;
        }
        if (err != CL_SUCCESS)
        {
            print_error(err, "Failed to execute kernel\n");
            return -3;
        }

        void *mapped = clEnqueueMapBuffer(queue, array, CL_TRUE, CL_MAP_READ, 0,
                                          chunk_bytes, 0, NULL, NULL, &err);
        if (err != CL_SUCCESS)
        {
            print_error(err, "Failed to map results\n");
            return -4;
        }
        const cl_uint *data = (const cl_uint *)mapped;

        // Verify the data
        const cl_uint expected = use_bitmap ? 0xFFFFFFFFu : 1u;
        for (cl_uint i = 0; i < full_words; i++)
        {
            if (data[i] != expected) errors++;
        }
        if (rem_bits && data[full_words] != ((1u << rem_bits) - 1u)) errors++;

        err = clEnqueueUnmapMemObject(queue, array, mapped, 0, NULL, NULL);
        if (err != CL_SUCCESS)
        {
            print_error(err, "Failed to unmap results\n");
            return -4;
        }

        cl_uint kernel_err = 0;
        err =
            clEnqueueReadBuffer(queue, error_buf, CL_TRUE, 0,
                                sizeof(kernel_err), &kernel_err, 0, NULL, NULL);
        if (err != CL_SUCCESS)
        {
            print_error(err, "Failed to read error buffer\n");
            return -4;
        }
        if (kernel_err != 0)
        {
            log_error("Kernel reported error flags: 0x%x.\n", kernel_err);
            errors++;
        }

        if (end_valid_index == total_threads) break;
        const cl_ulong step_threads =
            max_chunk_threads * (bufferStep ? (cl_ulong)bufferStep : 1ULL);
        if (step_threads >= total_threads - start_valid_index) break;
        start_valid_index += step_threads;
    }

    if (errors) log_error("%d errors.\n", errors);
    return errors;
}


#define set_min(x, y, z)                                                       \
    {                                                                          \
        if (x < min_x_size) x = min_x_size;                                    \
        if (y < min_y_size) y = min_y_size;                                    \
        if (z < min_z_size) z = min_z_size;                                    \
        if (x > max_x_size) x = max_x_size;                                    \
        if (y > max_y_size) y = max_y_size;                                    \
        if (z > max_z_size) z = max_z_size;                                    \
    }


int test_thread_dimensions(cl_device_id device, cl_context context,
                           cl_command_queue queue, cl_uint dimensions,
                           cl_uint min_dim, cl_uint max_dim, cl_uint quick_test,
                           cl_uint size_increase_per_iteration,
                           int explicit_local)
{
    clMemWrapper array;
    clMemWrapper error_buf;
    clProgramWrapper program;
    clKernelWrapper kernel;
    int err;
    cl_uint memory_size, max_memory_size;
    size_t max_local_workgroup_size[3];
    cl_uint device_max_dimensions;

    char dim_str[128];
    char dim_str2[128];

    if (dimensions > 3)
    {
        log_error("Invalid dimensions: %d\n", dimensions);
        return -1;
    }
    cl_uint max_x_size = max_dim, min_x_size = min_dim;
    cl_uint max_y_size = (dimensions > 1) ? max_dim : 1;
    cl_uint min_y_size = (dimensions > 1) ? min_dim : 1;
    cl_uint max_z_size = (dimensions > 2) ? max_dim : 1;
    cl_uint min_z_size = (dimensions > 2) ? min_dim : 1;

    if (gWimpyMode && !quick_test)
    {
        log_info("Wimpy mode enabled, skipping test\n");
        return 0;
    }

    // Unconditionally test larger sizes for CL 1.1
    log_info("Testing large global dimensions.\n");
    limit_size = 0;

    // Packing 32 work-items into each bitmap word requires device-scope
    // atomics so concurrent updates from distinct work-groups are race-free.
    const Version clc_version = get_max_OpenCL_C_for_context(context);
    if (clc_version == Version(0, 0)) return TEST_FAIL;

    bool use_bitmap = false;
    if (clc_version >= Version(3, 0))
    {
        OpenCLCFeatures features;
        err = get_device_cl_c_features(device, features);
        if (err != TEST_PASS) return TEST_FAIL;
        use_bitmap = features.supports__opencl_c_atomic_scope_device;
    }
    else if (clc_version >= Version(2, 0))
    {
        use_bitmap = true;
    }

    if (!use_bitmap)
    {
        log_info("Device-scope atomics not supported; using 1-word-per-item "
                 "atomic counter.\n");
    }

    if (quick_test)
        log_info("WARNING: Running quick test. This will only test the base "
                 "dimensions (power of two) and base-1 with all local threads "
                 "fixed in one dim.\n");

    // Verify that we can test this many dimensions
    err = clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS,
                          sizeof(device_max_dimensions), &device_max_dimensions,
                          NULL);
    test_error(err,
               "clGetDeviceInfo for CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS failed");

    if (dimensions > device_max_dimensions)
    {
        log_info("Can not test %d dimensions when device only supports %d.\n",
                 dimensions, device_max_dimensions);
        return 0;
    }

    log_info("Setting random seed to 0.\n");

    const cl_ulong index_limit = gHasLong ? std::numeric_limits<cl_ulong>::max()
                                          : std::numeric_limits<cl_uint>::max();
    const cl_ulong max_xy = (cl_ulong)max_x_size * max_y_size;
    if (max_xy > index_limit / max_z_size)
    {
        log_error("Requested dimensions exceed the available index range.\n");
        return TEST_FAIL;
    }
    const cl_ulong max_total_threads = max_xy * max_z_size;
    const bool use_64bit_index =
        max_total_threads > std::numeric_limits<cl_uint>::max();

    const char *sources[2] = { use_64bit_index ? "#define INDEX_T ulong\n"
                                               : "#define INDEX_T uint\n",
                               use_bitmap
                                   ? thread_dimension_kernel_code_atomic_bitmap
                                   : thread_dimension_kernel_code_atomic };
    err = create_single_kernel_helper(
        context, &program, &kernel, 2, sources,
        use_bitmap ? "test_thread_dimension_atomic_bitmap"
                   : "test_thread_dimension_atomic");
    test_error(err, "Unable to create testing kernel");

    err = clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_SIZES,
                          sizeof(max_local_workgroup_size),
                          max_local_workgroup_size, NULL);
    test_error(err, "clGetDeviceInfo failed for CL_DEVICE_MAX_WORK_ITEM_SIZES");

    // Get the maximum sizes supported by this device
    size_t max_workgroup_size = 0;
    cl_ulong max_allocation = 0;
    cl_ulong max_physical = 0;
    int found_size = 0;

    err = get_maximums(kernel, context, &max_workgroup_size, &max_allocation,
                       &max_physical);
    if (err != 0) return TEST_FAIL;

    // Make sure we don't try to allocate more than half the physical memory
    // present.
    if (max_allocation > (max_physical / 2))
    {
        log_info("Limiting max allocation to half of the maximum physical "
                 "memory (%gMB of %gMB physical).\n",
                 (max_physical / 2 / (1024.0 * 1024.0)),
                 (max_physical / (1024.0 * 1024.0)));
        max_allocation = max_physical / 2;
    }

    // Cap atomic bitmap to 256MB (2^31 work-items per pass) so per-chunk bit
    // offsets fit in 32-bit unsigned arithmetic, and 1-word-per-item counter to
    // 512MB.
    const cl_ulong max_cap = (use_bitmap ? 256ULL : 512ULL) * 1024 * 1024;
    if (max_allocation > max_cap)
    {
        log_info("Limiting max allocation to %gMB from device maximum "
                 "allocation of %gMB.\n",
                 (double)max_cap / (1024.0 * 1024.0),
                 (double)max_allocation / (1024.0 * 1024.0));
        max_allocation = max_cap;
    }

    const cl_ulong threads_per_word = use_bitmap ? 32ULL : 1ULL;
    const cl_ulong max_needed_words =
        div_round_up(max_total_threads, threads_per_word);
    const cl_ulong max_needed_bytes =
        (max_needed_words > max_cap / sizeof(cl_uint))
        ? max_cap
        : max_needed_words * sizeof(cl_uint);
    const cl_ulong target_size = bufferSize
        ? (cl_ulong)bufferSize
        : std::min(max_allocation, max_needed_bytes);
    auto align_to_uint = [](cl_ulong bytes) -> cl_uint {
        constexpr cl_ulong word_size = sizeof(cl_uint);
        return (cl_uint)std::max(word_size, (bytes / word_size) * word_size);
    };
    max_memory_size = align_to_uint(std::min(target_size, max_cap));
    memory_size = max_memory_size;

    log_info(
        "Memory allocation size to use is %gMB, max workgroup size is %d.\n",
        max_memory_size / (1024.0 * 1024.0), (int)max_workgroup_size);

    const cl_uint min_memory_size = align_to_uint(max_memory_size / 8);
    const cl_uint step = align_to_uint(max_memory_size / 16);
    while (!found_size && memory_size >= min_memory_size)
    {
        array =
            clCreateBuffer(context, CL_MEM_READ_WRITE, memory_size, NULL, &err);
        if (err == CL_MEM_OBJECT_ALLOCATION_FAILURE
            || err == CL_OUT_OF_HOST_MEMORY)
        {
            if (memory_size <= step) break;
            memory_size -= step;
            continue;
        }
        if (err)
        {
            print_error(err, "clCreateBuffer failed");
            return -1;
        }
        found_size = 1;
    }

    if (!found_size)
    {
        log_error("Failed to find a working size greater than 1/8th of the "
                  "reported allocation size.\n");
        return -1;
    }

    error_buf =
        clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(cl_uint), NULL, &err);
    test_error(err, "clCreateBuffer failed for error_buf");

    if (memory_size < max_memory_size)
    {
        log_info("Note: failed to allocate %gMB, using %gMB instead.\n",
                 max_memory_size / (1024.0 * 1024.0),
                 memory_size / (1024.0 * 1024.0));
    }

    int errors = 0;
    // Each dimension's size is multiplied by this amount on each iteration.
    //  uint size_increase_per_iteration = 4;
    // 1 test at the specified size
    // 2 tests with each dimensions +/- 1
    // 2 tests with all dimensions +/- 1
    // 2 random tests
    cl_uint tests_per_size = 1 + 2 * dimensions + 2 + 2;

    // 1 test with 1 as the local threads in each dimensions
    // 1 test with all the local threads in each dimension
    // 2 random tests
    cl_uint local_tests_per_size = 1 + dimensions + 2;
    if (explicit_local == 0 || quick_test) local_tests_per_size = 1;

    log_info("Testing with dimensions up to %s.\n",
             print_dimensions(dim_str, max_x_size, max_y_size, max_z_size,
                              dimensions));
    if (bufferSize)
    {
        log_info("Testing with buffer size %d.\n", bufferSize);
    }
    if (bufferStep)
    {
        log_info("Testing with buffer step %d.\n", bufferStep);
    }
    cl_uint x_size, y_size, z_size;

    MTdataHolder d(gRandomSeed);
    std::set<std::array<cl_uint, 6>> tested_configs;
    z_size = min_z_size;
    while (z_size <= max_z_size)
    {
        y_size = min_y_size;
        while (y_size <= max_y_size)
        {
            x_size = min_x_size;
            while (x_size <= max_x_size)
            {

                log_info("Base test size %s:\n",
                         print_dimensions(dim_str, x_size, y_size, z_size,
                                          dimensions));

                cl_uint sub_test;
                cl_uint final_x_size, final_y_size, final_z_size;
                for (sub_test = 0; sub_test < tests_per_size; sub_test++)
                {
                    final_x_size = x_size;
                    final_y_size = y_size;
                    final_z_size = z_size;

                    if (sub_test == 0)
                    {
                        if (DEBUG)
                            log_info("\tTesting with base dimensions %s.\n",
                                     print_dimensions(
                                         dim_str, final_x_size, final_y_size,
                                         final_z_size, dimensions));
                    }
                    else if (quick_test)
                    {
                        // If we are in quick mode just do 1 run with x-1, y-1,
                        // and z-1.
                        if (sub_test > 1) break;
                        final_x_size--;
                        final_y_size--;
                        final_z_size--;
                        set_min(final_x_size, final_y_size, final_z_size);
                        if (DEBUG)
                            log_info(
                                "\tTesting with all base dimensions - 1 %s.\n",
                                print_dimensions(dim_str, final_x_size,
                                                 final_y_size, final_z_size,
                                                 dimensions));
                    }
                    else if (sub_test <= dimensions * 2)
                    {
                        int dim_to_change = (sub_test - 1) % dimensions;
                        // log_info ("dim_to_change: %d (sub_test:%d) dimensions
                        // %d\n", dim_to_change,sub_test, dimensions);
                        int up_down = (sub_test > dimensions) ? 0 : 1;

                        if (dim_to_change == 0)
                        {
                            final_x_size += (up_down) ? -1 : +1;
                        }
                        else if (dim_to_change == 1)
                        {
                            final_y_size += (up_down) ? -1 : +1;
                        }
                        else if (dim_to_change == 2)
                        {
                            final_z_size += (up_down) ? -1 : +1;
                        }
                        else
                        {
                            log_error("Invalid dim_to_change: %d\n",
                                      dim_to_change);
                            return -1;
                        }
                        set_min(final_x_size, final_y_size, final_z_size);
                        if (DEBUG)
                            log_info(
                                "\tTesting with one base dimension +/- 1 %s.\n",
                                print_dimensions(dim_str, final_x_size,
                                                 final_y_size, final_z_size,
                                                 dimensions));
                    }
                    else if (sub_test == (dimensions * 2 + 1))
                    {
                        if (dimensions == 1) continue;
                        final_x_size--;
                        final_y_size--;
                        final_z_size--;
                        set_min(final_x_size, final_y_size, final_z_size);
                        if (DEBUG)
                            log_info(
                                "\tTesting with all base dimensions - 1 %s.\n",
                                print_dimensions(dim_str, final_x_size,
                                                 final_y_size, final_z_size,
                                                 dimensions));
                    }
                    else if (sub_test == (dimensions * 2 + 2))
                    {
                        if (dimensions == 1) continue;
                        final_x_size++;
                        final_y_size++;
                        final_z_size++;
                        set_min(final_x_size, final_y_size, final_z_size);
                        if (DEBUG)
                            log_info(
                                "\tTesting with all base dimensions + 1 %s.\n",
                                print_dimensions(dim_str, final_x_size,
                                                 final_y_size, final_z_size,
                                                 dimensions));
                    }
                    else
                    {
                        final_x_size =
                            (int)get_random_float(
                                0, (x_size / size_increase_per_iteration), d)
                            + x_size / size_increase_per_iteration;
                        final_y_size =
                            (int)get_random_float(
                                0, (y_size / size_increase_per_iteration), d)
                            + y_size / size_increase_per_iteration;
                        final_z_size =
                            (int)get_random_float(
                                0, (z_size / size_increase_per_iteration), d)
                            + z_size / size_increase_per_iteration;
                        set_min(final_x_size, final_y_size, final_z_size);
                        if (DEBUG)
                            log_info("\tTesting with random dimensions %s.\n",
                                     print_dimensions(
                                         dim_str, final_x_size, final_y_size,
                                         final_z_size, dimensions));
                    }

                    cl_ulong total_global_size = (cl_ulong)final_x_size
                        * (cl_ulong)final_y_size * (cl_ulong)final_z_size;
                    if (limit_size
                        && total_global_size
                            >= MAX_TOTAL_GLOBAL_THREADS_FOR_TEST)
                    {
                        log_info("Skipping size %s as it exceeds max test "
                                 "threads of %d.\n",
                                 print_dimensions(dim_str, final_x_size,
                                                  final_y_size, final_z_size,
                                                  dimensions),
                                 MAX_TOTAL_GLOBAL_THREADS_FOR_TEST);
                        continue;
                    }

                    cl_uint local_test;
                    cl_uint local_x_size, local_y_size, local_z_size;
                    for (local_test = 0; local_test < local_tests_per_size;
                         local_test++)
                    {

                        local_x_size = 1;
                        local_y_size = 1;
                        local_z_size = 1;

                        if (local_test == 0)
                        {
                        }
                        else if (local_test <= dimensions)
                        {
                            int dim_to_change = (local_test - 1) % dimensions;
                            if (dim_to_change == 0)
                            {
                                local_x_size = (cl_uint)max_workgroup_size;
                            }
                            else if (dim_to_change == 1)
                            {
                                local_y_size = (cl_uint)max_workgroup_size;
                            }
                            else if (dim_to_change == 2)
                            {
                                local_z_size = (cl_uint)max_workgroup_size;
                            }
                            else
                            {
                                log_error("Invalid dim_to_change: %d\n",
                                          dim_to_change);
                                return -1;
                            }
                        }
                        else
                        {
                            local_x_size = (int)get_random_float(
                                1, (int)max_workgroup_size, d);
                            while ((local_x_size > 1)
                                   && (final_x_size % local_x_size != 0))
                                local_x_size--;
                            int remainder = (int)floor(
                                (double)max_workgroup_size / local_x_size);
                            // Evenly prefer dimensions 2 and 1 first
                            if (local_test % 2)
                            {
                                if (dimensions > 1)
                                {
                                    local_y_size = (int)get_random_float(
                                        1, (int)remainder, d);
                                    while (
                                        (local_y_size > 1)
                                        && (final_y_size % local_y_size != 0))
                                        local_y_size--;
                                    remainder = (int)floor((double)remainder
                                                           / local_y_size);
                                }
                                if (dimensions > 2)
                                {
                                    local_z_size = (int)get_random_float(
                                        1, (int)remainder, d);
                                    while (
                                        (local_z_size > 1)
                                        && (final_z_size % local_z_size != 0))
                                        local_z_size--;
                                }
                            }
                            else
                            {
                                if (dimensions > 2)
                                {
                                    local_z_size = (int)get_random_float(
                                        1, (int)remainder, d);
                                    while (
                                        (local_z_size > 1)
                                        && (final_z_size % local_z_size != 0))
                                        local_z_size--;
                                    remainder = (int)floor((double)remainder
                                                           / local_z_size);
                                }
                                if (dimensions > 1)
                                {
                                    local_y_size = (int)get_random_float(
                                        1, (int)remainder, d);
                                    while (
                                        (local_y_size > 1)
                                        && (final_y_size % local_y_size != 0))
                                        local_y_size--;
                                }
                            }
                        }

                        // Put all the threads in one dimension to speed up the
                        // test in quick mode.
                        if (quick_test)
                        {
                            local_y_size = 1;
                            local_z_size = 1;
                            local_x_size = 1;
                            if (final_z_size > final_y_size
                                && final_z_size > final_x_size)
                                local_z_size = (cl_uint)max_workgroup_size;
                            else if (final_y_size > final_x_size)
                                local_y_size = (cl_uint)max_workgroup_size;
                            else
                                local_x_size = (cl_uint)max_workgroup_size;
                        }

                        if (local_x_size > max_local_workgroup_size[0])
                            local_x_size = (int)max_local_workgroup_size[0];
                        if (dimensions > 1
                            && local_y_size > max_local_workgroup_size[1])
                            local_y_size = (int)max_local_workgroup_size[1];
                        if (dimensions > 2
                            && local_z_size > max_local_workgroup_size[2])
                            local_z_size = (int)max_local_workgroup_size[2];

                        // Cleanup the local dimensions
                        while ((local_x_size > 1)
                               && (final_x_size % local_x_size != 0))
                            local_x_size--;
                        while ((local_y_size > 1)
                               && (final_y_size % local_y_size != 0))
                            local_y_size--;
                        while ((local_z_size > 1)
                               && (final_z_size % local_z_size != 0))
                            local_z_size--;
                        if (explicit_local == 0)
                        {
                            local_x_size = 0;
                            local_y_size = 0;
                            local_z_size = 0;
                        }

                        // Skip duplicate (global, local) launches produced by
                        // dimension clamping or random collisions without
                        // dropping distinct random local configurations.
                        if (!tested_configs
                                 .insert({ final_x_size, final_y_size,
                                           final_z_size, local_x_size,
                                           local_y_size, local_z_size })
                                 .second)
                        {
                            continue;
                        }

                        if (DEBUG)
                            log_info("\t\tTesting local size %s.\n",
                                     print_dimensions(
                                         dim_str, local_x_size, local_y_size,
                                         local_z_size, dimensions));

                        if (explicit_local == 0)
                        {
                            log_info("\tTesting global %s local [NULL]...\n",
                                     print_dimensions(
                                         dim_str, final_x_size, final_y_size,
                                         final_z_size, dimensions));
                        }
                        else
                        {
                            log_info("\tTesting global %s local %s...\n",
                                     print_dimensions(dim_str, final_x_size,
                                                      final_y_size,
                                                      final_z_size, dimensions),
                                     print_dimensions2(
                                         dim_str2, local_x_size, local_y_size,
                                         local_z_size, dimensions));
                        }

                        // Avoid running with very small local sizes on very
                        // large global sizes
                        cl_uint total_local_size =
                            local_x_size * local_y_size * local_z_size;
                        if (total_local_size < max_workgroup_size)
                        {
                            if (((total_global_size > 16384ULL * 16384ULL)
                                 && (total_local_size < 64))
                                || ((total_global_size > 8192ULL * 8192ULL)
                                    && (total_local_size < 16)))
                            {
                                log_info("Skipping test as local_size is small "
                                         "and it will take a long time.\n");
                                continue;
                            }
                        }

                        err =
                            run_test(context, queue, kernel, array, error_buf,
                                     memory_size, dimensions, final_x_size,
                                     final_y_size, final_z_size, local_x_size,
                                     local_y_size, local_z_size, explicit_local,
                                     use_bitmap, use_64bit_index);

                        // If we failed to execute, then return so we don't
                        // crash.
                        if (err < 0)
                        {
                            return -1;
                        }

                        // Otherwise, if we had errors add them up.
                        if (err)
                        {
                            log_error("Test global %s local %s failed.\n",
                                      print_dimensions(
                                          dim_str, final_x_size, final_y_size,
                                          final_z_size, dimensions),
                                      print_dimensions2(
                                          dim_str2, local_x_size, local_y_size,
                                          local_z_size, dimensions));
                            errors++;
                            return -1;
                        }


                        // Only test one config in quick mode.
                        if (quick_test) break;
                    } // local_test size
                } // sub_test
                  // Increment the x_size
                if (x_size == max_x_size) break;
                x_size *= size_increase_per_iteration;
                if (x_size > max_x_size) x_size = max_x_size;
            } // x_size
              // Increment the y_size
            if (y_size == max_y_size) break;
            y_size *= size_increase_per_iteration;
            if (y_size > max_y_size) y_size = max_y_size;
        } // y_size
          // Increment the z_size
        if (z_size == max_z_size) break;
        z_size *= size_increase_per_iteration;
        if (z_size > max_z_size) z_size = max_z_size;
    } // z_size


    if (errors) log_error("%d total errors.\n", errors);
    return errors;
}

#define QUICK 1
#define FULL 0

REGISTER_TEST(quick_1d_explicit_local)
{
    return test_thread_dimensions(
        device, context, queue, 1, 1,
        maxThreadDimension ? maxThreadDimension : 65536 * 512, QUICK, 4, 1);
}

REGISTER_TEST(quick_2d_explicit_local)
{
    return test_thread_dimensions(
        device, context, queue, 2, 1,
        maxThreadDimension ? maxThreadDimension : 65536 / 4, QUICK, 16, 1);
}

REGISTER_TEST(quick_3d_explicit_local)
{
    return test_thread_dimensions(
        device, context, queue, 3, 1,
        maxThreadDimension ? maxThreadDimension : 1024, QUICK, 32, 1);
}


REGISTER_TEST(quick_1d_implicit_local)
{
    return test_thread_dimensions(
        device, context, queue, 1, 1,
        maxThreadDimension ? maxThreadDimension : 65536 * 256, QUICK, 4, 0);
}

REGISTER_TEST(quick_2d_implicit_local)
{
    return test_thread_dimensions(
        device, context, queue, 2, 1,
        maxThreadDimension ? maxThreadDimension : 65536 / 4, QUICK, 16, 0);
}

REGISTER_TEST(quick_3d_implicit_local)
{
    return test_thread_dimensions(
        device, context, queue, 3, 1,
        maxThreadDimension ? maxThreadDimension : 1024, QUICK, 32, 0);
}


REGISTER_TEST(full_1d_explicit_local)
{
    return test_thread_dimensions(
        device, context, queue, 1, 1,
        maxThreadDimension ? maxThreadDimension : 65536 * 512, FULL, 4, 1);
}

REGISTER_TEST(full_2d_explicit_local)
{
    return test_thread_dimensions(
        device, context, queue, 2, 1,
        maxThreadDimension ? maxThreadDimension : 65536 / 4, FULL, 16, 1);
}

REGISTER_TEST(full_3d_explicit_local)
{
    return test_thread_dimensions(
        device, context, queue, 3, 1,
        maxThreadDimension ? maxThreadDimension : 1024, FULL, 32, 1);
}


REGISTER_TEST(full_1d_implicit_local)
{
    return test_thread_dimensions(
        device, context, queue, 1, 1,
        maxThreadDimension ? maxThreadDimension : 65536 * 256, FULL, 4, 0);
}

REGISTER_TEST(full_2d_implicit_local)
{
    return test_thread_dimensions(
        device, context, queue, 2, 1,
        maxThreadDimension ? maxThreadDimension : 65536 / 4, FULL, 16, 0);
}

REGISTER_TEST(full_3d_implicit_local)
{
    return test_thread_dimensions(
        device, context, queue, 3, 1,
        maxThreadDimension ? maxThreadDimension : 1024, FULL, 32, 0);
}
