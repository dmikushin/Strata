#pragma once
#include "layout.hpp"
#include <map>
#include <memory>
#include <vector>
#include <filesystem>
#include <string>
namespace glimmer {
struct Tensor {
    const uint8_t* data;
    size_t bytes;
    std::vector<size_t> shape;
    std::string dtype;
};
struct Matrix {
    int n,k;
    const uint8_t* codes;
    const uint8_t* scale;
    const uint8_t* offset;
};
class Weights {
    std::vector<std::shared_ptr<const uint8_t>> maps;
    std::vector<size_t> map_bytes;
    std::map<std::string,Tensor> tensors;
    std::map<std::string,Matrix> linear;
public:
    // All returned views borrow this mapping. Vision is checked but not exposed.
    explicit Weights(const std::filesystem::path& root,bool assistant);
    const auto& matrices()const{return linear;}
    const auto& views()const{return tensors;}
    const Tensor& at(const std::string& name)const{return tensors.at(name);}
    // The mapping is only read while the model is packed into device memory; after that the
    // resident file pages are dead weight in the process RSS (~16 GB of safetensors). Dropping
    // them keeps the mapping valid (a later read just faults the page back from the file).
    void drop_cached()const;
};
struct Slice {int row,n,col,k;};
struct AlignedFree {void operator()(void*)const noexcept;};
struct Packed {
    Layout layout;
    std::unique_ptr<uint8_t,AlignedFree> codes;
    std::unique_ptr<Params,AlignedFree> params;
};
struct Raw {std::vector<uint8_t> codes,scale,offset;};
Packed pack(Matrix m, Slice s);
Raw inverse(const Packed& p);
}
