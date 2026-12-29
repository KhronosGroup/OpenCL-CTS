// Copyright (c) 2024-2026 The Khronos Group Inc.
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

#ifndef COOPERATIVE_MATRIX_PROGRAM_HPP
#define COOPERATIVE_MATRIX_PROGRAM_HPP

#include <cstdint>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "cooperative_matrix.hpp"

// Program binary/source and kernel argument data.
struct Program
{
    // Number of kernel arguments.
    static constexpr size_t numKernelArgs = 4;

    // SPIR-V binary, populated by SpirVProgramGenerator.
    std::vector<uint32_t> spirvBinary;

    // OpenCL C kernel source, populated by OpenCLCProgramGenerator.
    std::string openclCSource;
};

// Program generator for a given variant and operation, targeting the
// SPIR-V-level cl_khr_cooperative_matrix (SPV_KHR_cooperative_matrix).
class SpirVProgramGenerator {
public:
    SpirVProgramGenerator(const Variant &variant, CoopMatOp op)
        : variant(variant), op(op), muladdOperand("")
    {}

    // Generate a SPIR-V binary.
    bool generateSpirv(Program *prog_out);

private:
    void genTypeDecls();
    void genSizeConstants();
    void genConstants();
    void genMatrixTypes();
    void genVariables();
    void genBody();

    bool needsConversion() const;
    std::string emitConversion();

    std::ostringstream spirv_text;
    const Variant &variant;
    CoopMatOp op;
    std::string muladdOperand; // Includes leading space unless empty
};

// Program generator for a given variant and operation, targeting the
// OpenCL C source-level cl_khr_cooperative_matrix.
class OpenCLCProgramGenerator {
public:
    OpenCLCProgramGenerator(const Variant &variant, CoopMatOp op)
        : variant(variant), op(op)
    {}

    // Generate OpenCL C kernel source.
    bool generate(Program *prog_out);

private:
    void genTypeDecls();
    void genVariables();
    void genBody();

    std::string
    coopMatTypedef(cl_device_cooperative_matrix_component_type_khr type,
                   cl_uint rows, cl_uint cols, MatrixType::Use use,
                   const char *indent = "    ");

    std::ostringstream source;
    std::set<std::string> emittedTypedefs;
    const Variant &variant;
    CoopMatOp op;
};

#endif // COOPERATIVE_MATRIX_PROGRAM_HPP
