/*!
 * \file confusion_transpose_d_def.cpp
 * \brief ConfusionTransposeD 算子定义（DataTypeForBinQuery 折叠为单二进制）
 */
#include "register/op_def_registry.h"
#include <vector>

namespace ops {
class ConfusionTransposeD : public OpDef {
public:
    explicit ConfusionTransposeD(const char* name) : OpDef(name)
    {
        // All 11 registered dtypes are pure bit-level permutations (1/2/4/8B);
        // fold bin query to DT_FLOAT so all 11 dtypes share 1 compiled binary!
        const std::vector<ge::DataType> dtypes = {
            ge::DT_FLOAT16,
            ge::DT_FLOAT,
            ge::DT_BF16,
            ge::DT_INT8,
            ge::DT_INT16,
            ge::DT_INT32,
            ge::DT_INT64,
            ge::DT_UINT8,
            ge::DT_UINT16,
            ge::DT_UINT32,
            ge::DT_UINT64
        };
        const std::vector<ge::DataType> binQuery(dtypes.size(), ge::DT_FLOAT);
        const std::vector<ge::Format> nd(dtypes.size(), ge::FORMAT_ND);

        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(dtypes)
            .DataTypeForBinQuery(binQuery)
            .Format(nd)
            .UnknownShapeFormat(nd)
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(dtypes)
            .DataTypeForBinQuery(binQuery)
            .Format(nd)
            .UnknownShapeFormat(nd)
            .AutoContiguous();
        this->Attr("perm")
            .AttrType(REQUIRED)
            .ListInt();
        this->Attr("shape")
            .AttrType(REQUIRED)
            .ListInt();
        this->Attr("transpose_first")
            .AttrType(REQUIRED)
            .Bool();
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(ConfusionTransposeD);
} // namespace ops
