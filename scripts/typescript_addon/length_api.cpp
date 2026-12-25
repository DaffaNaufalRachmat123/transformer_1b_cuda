#include "bpe_tokenizer.h"
static BPEEncoder encoder;
extern "C" int init_bpe(const char* path) { return encoder.load(path); }
extern "C" int bpe_length(const char* text, size_t n) {
    return static_cast<int>(encoder.encode(std::string(text,n),true,false).size());
}
