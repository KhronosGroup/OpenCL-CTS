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

#include "program.hpp"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#include "cooperative_matrix.hpp"

extern const TestContext *gTestContext;

namespace {

const char *oclScalarType(cl_device_cooperative_matrix_component_type_khr t)
{
    switch (t)
    {
        case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_FP16_KHR:
            return "half";
        case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_FP32_KHR:
            return "float";
        case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_FP64_KHR:
            return "double";
        case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_SINT8_KHR:
            return "char";
        case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_UINT8_KHR:
            return "uchar";
        case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_SINT16_KHR:
            return "short";
        case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_UINT16_KHR:
            return "ushort";
        case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_SINT32_KHR:
            return "int";
        case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_UINT32_KHR:
            return "uint";
        case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_SINT64_KHR:
            return "long";
        case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_UINT64_KHR:
            return "ulong";
        default: return "???";
    }
}

std::string oclBufferType(const BufferDescriptor &d)
{
    std::string res = oclScalarType(d.elementType.scalarType);
    if (d.elementType.vectorLength > 1)
    {
        res += std::to_string(d.elementType.vectorLength);
    }
    return res;
}

const char *useEnumName(MatrixType::Use use)
{
    switch (use)
    {
        case MatrixType::Use::A: return "CLK_COOPERATIVE_MATRIX_A";
        case MatrixType::Use::B: return "CLK_COOPERATIVE_MATRIX_B";
        case MatrixType::Use::Acc: return "CLK_COOPERATIVE_MATRIX_ACCUMULATOR";
    }
    assert(false && "unexpected coop_mat use");
    std::abort();
}

const char *useNameSuffix(MatrixType::Use use)
{
    switch (use)
    {
        case MatrixType::Use::A: return "A";
        case MatrixType::Use::B: return "B";
        case MatrixType::Use::Acc: return "Acc";
    }
    assert(false && "unexpected coop_mat use");
    std::abort();
}

const char *layoutEnumName(Layout layout)
{
    return layout == Layout::RowMajor
        ? "CLK_COOPERATIVE_MATRIX_LAYOUT_ROW_MAJOR"
        : "CLK_COOPERATIVE_MATRIX_LAYOUT_COLUMN_MAJOR";
}

// Name of the typedef for a coop_mat-attributed type of the given shape/use,
// e.g. "coop_mat_float_8x8_A_t".
std::string
coopMatTypedefName(cl_device_cooperative_matrix_component_type_khr type,
                   cl_uint rows, cl_uint cols, MatrixType::Use use)
{
    std::ostringstream os;
    os << "coop_mat_" << oclScalarType(type) << "_" << rows << "x" << cols
       << "_" << useNameSuffix(use) << "_t";
    return os.str();
}

// Returns the input matrix and coop_mat Use tag that corresponds to a
// unary/binary Variant's OperandOrder.
void getOperand(const Variant &variant, const Matrix *&mat,
                MatrixType::Use &use)
{
    switch (variant.order)
    {
        case Variant::OperandOrder::OpA:
        case Variant::OperandOrder::OpAA:
            mat = &variant.inputA;
            use = MatrixType::Use::A;
            return;
        case Variant::OperandOrder::OpB:
        case Variant::OperandOrder::OpBB:
            mat = &variant.inputB;
            use = MatrixType::Use::B;
            return;
        case Variant::OperandOrder::OpC:
        case Variant::OperandOrder::OpCC:
            mat = &variant.inputC;
            use = MatrixType::Use::Acc;
            return;
        case Variant::OperandOrder::OpABC:
            assert(false && "OpABC has no single operand");
            std::abort();
    }
}

struct OperandBuffer
{
    const char *ptrName;
    Layout layout;
    uint32_t stride;
};

OperandBuffer getOperandBuffer(const Variant &variant)
{
    switch (variant.order)
    {
        case Variant::OperandOrder::OpA:
        case Variant::OperandOrder::OpAA:
            return { "inA", variant.layoutA, variant.strideA };
        case Variant::OperandOrder::OpB:
        case Variant::OperandOrder::OpBB:
            return { "inB", variant.layoutB, variant.strideB };
        case Variant::OperandOrder::OpC:
        case Variant::OperandOrder::OpCC:
            return { "inC", variant.layoutC, variant.strideC };
        case Variant::OperandOrder::OpABC:
            assert(false && "OpABC has no single operand");
            std::abort();
    }
}

} // namespace

std::string OpenCLCProgramGenerator::coopMatTypedef(
    cl_device_cooperative_matrix_component_type_khr type, cl_uint rows,
    cl_uint cols, MatrixType::Use use, const char *indent)
{
    std::string name = coopMatTypedefName(type, rows, cols, use);
    if (emittedTypedefs.insert(name).second)
    {
        source << indent << R"(typedef )" << oclScalarType(type) << R"( )"
               << name << R"( __attribute__((coop_mat(memory_scope_sub_group, )"
               << rows << R"(, )" << cols << R"(, )" << useEnumName(use)
               << R"()));
)";
    }
    return name;
}

void OpenCLCProgramGenerator::genTypeDecls()
{
    if (op == CoopMatOp::func)
    {
        const Matrix *mat;
        MatrixType::Use use;
        getOperand(variant, mat, use);
        std::string t =
            coopMatTypedef(mat->elementType, mat->nRows, mat->nCols, use, "");
        source << t << R"( identity()" << t << R"( m)
{
    return m;
}

)";
    }
}

void OpenCLCProgramGenerator::genVariables()
{
    if (op == CoopMatOp::copy_workgroup)
    {
        const BufferDescriptor &inputDesc = variant.getUnaryInputDescriptor();
        const size_t numWorkgroupElements = bufferSizeOf(inputDesc)
            / bufferElementTypeSizeOf(inputDesc.elementType);
        const uint32_t alignment =
            std::max(elementSizeOf(variant.output.elementType),
                     gTestContext->devicePointerAlignment);
        source << R"(    __local )" << oclBufferType(inputDesc)
               << R"( sharedBuffer[)" << numWorkgroupElements
               << R"(] __attribute__((aligned()" << alignment << R"()));
)";
    }
}

void OpenCLCProgramGenerator::genBody()
{
    switch (op)
    {
        case CoopMatOp::length: {
            const Matrix *mat;
            MatrixType::Use use;
            getOperand(variant, mat, use);
            OperandBuffer ob = getOperandBuffer(variant);
            source << R"(    )"
                   << coopMatTypedef(mat->elementType, mat->nRows, mat->nCols,
                                     use)
                   << R"( matA;
    matA = coop_mat_load()"
                   << ob.ptrName << R"(, matA, )" << layoutEnumName(ob.layout)
                   << R"(, )" << ob.stride << R"();
    out[slid] = coop_mat_length(matA);
)";
            break;
        }

        case CoopMatOp::constant:
        case CoopMatOp::composite: {
            const Matrix *mat;
            MatrixType::Use use;
            getOperand(variant, mat, use);
            std::string t =
                coopMatTypedef(mat->elementType, mat->nRows, mat->nCols, use);
            source << R"(    )" << t << R"( result;
    result = coop_mat_init(result, )";
            if (op == CoopMatOp::constant)
                source << "(" << oclScalarType(mat->elementType) << ")123";
            else
                source << getOperandBuffer(variant).ptrName << "[0]";
            source << R"();
    coop_mat_store(out, result, )"
                   << layoutEnumName(variant.layoutRes) << R"(, )"
                   << variant.strideRes << R"();
)";
            break;
        }

        case CoopMatOp::copy:
        case CoopMatOp::copy_stride0:
        case CoopMatOp::composite_rvalue:
        case CoopMatOp::multicomponent_load:
        case CoopMatOp::multicomponent_store: {
            const Matrix *mat;
            MatrixType::Use use;
            getOperand(variant, mat, use);
            OperandBuffer ob = getOperandBuffer(variant);
            const std::string matType =
                coopMatTypedef(mat->elementType, mat->nRows, mat->nCols, use);
            source << R"(    )" << matType << R"( matSrc;
    matSrc = coop_mat_load()"
                   << ob.ptrName << R"(, matSrc, )" << layoutEnumName(ob.layout)
                   << R"(, )" << ob.stride << R"();
)";
            const char *storedMatrix = "matSrc";
            if (op == CoopMatOp::composite_rvalue)
            {
                source << R"(    )" << matType << R"( result;
    result = coop_mat_init(result, ()"
                       << oclScalarType(mat->elementType) << R"()0);
    const uint length = coop_mat_length(matSrc);
    for (uint i = 0; i < length; ++i)
    {
        result[i] = matSrc[i];
    }
)";
                storedMatrix = "result";
            }
            source << R"(    coop_mat_store(out, )" << storedMatrix << R"(, )"
                   << layoutEnumName(variant.layoutRes) << R"(, )"
                   << variant.strideRes << R"();
)";
            break;
        }

        case CoopMatOp::copy_workgroup: {
            const Matrix *mat;
            MatrixType::Use use;
            getOperand(variant, mat, use);
            OperandBuffer ob = getOperandBuffer(variant);
            source << R"(    )"
                   << coopMatTypedef(mat->elementType, mat->nRows, mat->nCols,
                                     use)
                   << R"( matSrc;
    matSrc = coop_mat_load()"
                   << ob.ptrName << R"(, matSrc, )" << layoutEnumName(ob.layout)
                   << R"(, )" << ob.stride << R"();
    coop_mat_store(&sharedBuffer[0], matSrc, )"
                   << layoutEnumName(ob.layout) << R"(, )" << ob.stride << R"();
    barrier(CLK_LOCAL_MEM_FENCE);
    matSrc = coop_mat_load(&sharedBuffer[0], matSrc, )"
                   << layoutEnumName(ob.layout) << R"(, )" << ob.stride << R"();
    coop_mat_store(out, matSrc, )"
                   << layoutEnumName(variant.layoutRes) << R"(, )"
                   << variant.strideRes << R"();
)";
            break;
        }

        case CoopMatOp::composite_array:
            // OpenCL C prohibits arrays of cooperative matrices.
            assert(false
                   && "op has no OpenCL C equivalent, should have been "
                      "skipped in runAll()");
            std::abort();

        case CoopMatOp::convert: {
            const Matrix *mat;
            MatrixType::Use use;
            getOperand(variant, mat, use);
            OperandBuffer ob = getOperandBuffer(variant);
            const std::string srcType =
                coopMatTypedef(mat->elementType, mat->nRows, mat->nCols, use);
            const std::string dstType =
                coopMatTypedef(variant.output.elementType, variant.output.nRows,
                               variant.output.nCols, use);
            source << R"(    )" << srcType << R"( matSrc;
    matSrc = coop_mat_load()"
                   << ob.ptrName << R"(, matSrc, )" << layoutEnumName(ob.layout)
                   << R"(, )" << ob.stride << R"();
    )" << dstType << R"( result;
    result = coop_mat_init(result, matSrc);
    coop_mat_store(out, result, )"
                   << layoutEnumName(variant.layoutRes) << R"(, )"
                   << variant.strideRes << R"();
)";
            break;
        }

        case CoopMatOp::negate: {
            const Matrix *mat;
            MatrixType::Use use;
            getOperand(variant, mat, use);
            OperandBuffer ob = getOperandBuffer(variant);
            std::string t =
                coopMatTypedef(mat->elementType, mat->nRows, mat->nCols, use);
            source << R"(    )" << t << R"( matA;
    matA = coop_mat_load()"
                   << ob.ptrName << R"(, matA, )" << layoutEnumName(ob.layout)
                   << R"(, )" << ob.stride << R"();
    )" << t << R"( result;
    result = -matA;
    coop_mat_store(out, result, )"
                   << layoutEnumName(variant.layoutRes) << R"(, )"
                   << variant.strideRes << R"();
)";
            break;
        }

        case CoopMatOp::add:
        case CoopMatOp::sub:
        case CoopMatOp::mul:
        case CoopMatOp::div: {
            const Matrix *mat;
            MatrixType::Use use;
            getOperand(variant, mat, use);
            const char *cop = op == CoopMatOp::add ? "+"
                : op == CoopMatOp::sub             ? "-"
                : op == CoopMatOp::mul             ? "*"
                                                   : "/";
            std::string t =
                coopMatTypedef(mat->elementType, mat->nRows, mat->nCols, use);
            source << R"(    )" << t << R"( matA;
    matA = coop_mat_load(inA, matA, )"
                   << layoutEnumName(variant.layoutA) << R"(, )"
                   << variant.strideA << R"();
    )" << t << R"( matB;
    matB = coop_mat_load(inB, matB, )"
                   << layoutEnumName(variant.layoutB) << R"(, )"
                   << variant.strideB << R"();
    )" << t << R"( result;
    result = matA )"
                   << cop << R"( matB;
    coop_mat_store(out, result, )"
                   << layoutEnumName(variant.layoutRes) << R"(, )"
                   << variant.strideRes << R"();
)";
            break;
        }

        case CoopMatOp::matrixmuladd:
        case CoopMatOp::matrixmuladd_wrapping:
        case CoopMatOp::matrixmuladd_stride0:
        case CoopMatOp::matrixmuladd_saturating: {
            std::string tA =
                coopMatTypedef(variant.inputA.elementType, variant.inputA.nRows,
                               variant.inputA.nCols, MatrixType::Use::A);
            std::string tB =
                coopMatTypedef(variant.inputB.elementType, variant.inputB.nRows,
                               variant.inputB.nCols, MatrixType::Use::B);
            std::string tC =
                coopMatTypedef(variant.inputC.elementType, variant.inputC.nRows,
                               variant.inputC.nCols, MatrixType::Use::Acc);
            std::string tR =
                coopMatTypedef(variant.output.elementType, variant.output.nRows,
                               variant.output.nCols, MatrixType::Use::Acc);
            std::vector<const char *> operands;
            const auto addOperand = [&operands](bool condition,
                                                const char *operand) {
                if (condition) operands.push_back(operand);
            };
            addOperand(isSignedIntType(variant.inputA.elementType),
                       "CLK_COOPERATIVE_MATRIX_OPERAND_MATRIX_A_SIGNED");
            addOperand(isSignedIntType(variant.inputB.elementType),
                       "CLK_COOPERATIVE_MATRIX_OPERAND_MATRIX_B_SIGNED");
            addOperand(isSignedIntType(variant.inputC.elementType),
                       "CLK_COOPERATIVE_MATRIX_OPERAND_MATRIX_C_SIGNED");
            addOperand(isSignedIntType(variant.output.elementType),
                       "CLK_COOPERATIVE_MATRIX_OPERAND_MATRIX_RESULT_SIGNED");
            addOperand(
                variant.isSaturating,
                "CLK_COOPERATIVE_MATRIX_OPERAND_SATURATING_ACCUMULATION");
            source << R"(    )" << tA << R"( matA;
    matA = coop_mat_load(inA, matA, )"
                   << layoutEnumName(variant.layoutA) << R"(, )"
                   << variant.strideA << R"();
    )" << tB << R"( matB;
    matB = coop_mat_load(inB, matB, )"
                   << layoutEnumName(variant.layoutB) << R"(, )"
                   << variant.strideB << R"();
    )" << tC << R"( matC;
    matC = coop_mat_load(inC, matC, )"
                   << layoutEnumName(variant.layoutC) << R"(, )"
                   << variant.strideC << R"();
    )" << tR << R"( result;
    result = coop_mat_mulAdd(matA, matB, matC)";
            if (!operands.empty())
            {
                source << R"(, )";
                for (size_t i = 0; i < operands.size(); ++i)
                {
                    if (i != 0) source << R"( | )";
                    source << operands[i];
                }
            }
            source << R"();
    coop_mat_store(out, result, )"
                   << layoutEnumName(variant.layoutRes) << R"(, )"
                   << variant.strideRes << R"();
)";
            break;
        }

        case CoopMatOp::matrixmuladd_array:
            // No OpenCL C equivalent; CoopMatTest::runAll() skips
            // this op before any OpenCL C generator is invoked.
            assert(false
                   && "op has no OpenCL C equivalent, should have been "
                      "skipped in runAll()");
            std::abort();

        case CoopMatOp::func: {
            const Matrix *mat;
            MatrixType::Use use;
            getOperand(variant, mat, use);
            OperandBuffer ob = getOperandBuffer(variant);
            std::string t =
                coopMatTypedef(mat->elementType, mat->nRows, mat->nCols, use);
            source << R"(    )" << t << R"( mat;
    mat = coop_mat_load()"
                   << ob.ptrName << R"(, mat, )" << layoutEnumName(ob.layout)
                   << R"(, )" << ob.stride << R"();
    )" << t << R"( matO;
    matO = identity(mat);
    coop_mat_store(out, matO, )"
                   << layoutEnumName(variant.layoutRes) << R"(, )"
                   << variant.strideRes << R"();
)";
            break;
        }
    }
}

bool OpenCLCProgramGenerator::generate(Program *prog_out)
{
    // Gather kernel argument information
    bool needsFp16 = false;
    bool needsFp64 = false;
    for (size_t i = 0; i < Program::numKernelArgs; i++)
    {
        needsFp16 |= variant.getBufferDescriptor(i).elementType.scalarType
            == CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_FP16_KHR;
        needsFp64 |= variant.getMatrix(i).elementType
                == CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_FP64_KHR
            || variant.getBufferDescriptor(i).elementType.scalarType
                == CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_FP64_KHR;
    }

    genTypeDecls();

    const bool needsSlid = op == CoopMatOp::length;

    source << R"(__kernel void testCoopMat(global )"
           << oclBufferType(variant.inputADesc) << R"( *inA, global )"
           << oclBufferType(variant.inputBDesc) << R"( *inB, global )"
           << oclBufferType(variant.inputCDesc) << R"( *inC, global )"
           << oclBufferType(variant.outputDesc) << R"( *out)
{
)";
    if (needsSlid)
    {
        source << "    uint slid = get_sub_group_local_id();\n";
    }

    genVariables();
    genBody();

    source << "}\n";

    std::ostringstream result;
    result << "#pragma OPENCL EXTENSION cl_khr_cooperative_matrix : enable\n";

    // Enable the extension when subgroup functions are provided through it.
    if (needsSlid)
    {
        result << "#pragma OPENCL EXTENSION cl_khr_subgroups : enable\n";
    }

    // double requires the cl_khr_fp64 extension to be enabled
    if (needsFp64)
    {
        result << "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n";
    }

    // half requires the cl_khr_fp16 extension to be enabled
    if (needsFp16)
    {
        result << "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n";
    }

    result << source.str();
    prog_out->openclCSource = result.str();
    return true;
}
