// Count actual bpe_v9 source tokens per serialized shard, including its separators.
#include "bpe_tokenizer.h"
#include <fstream>
#include <iostream>
#include <string>
int main(int argc, char** argv) {
    BPEEncoder tok;
    if (argc < 3 || !tok.load(argv[1])) return 1;
    for (int i = 2; i < argc; ++i) {
        std::ifstream in(argv[i]);
        if (!in) return 2;
        std::string line, doc;
        uint64_t tokens = 0, docs = 0;
        while (std::getline(in, line)) {
            doc += line + "\n";
            if (line != "<|endoftext|>") continue;
            tokens += tok.encode(doc, false, false).size();
            ++docs;
            doc.clear();
        }
        if (!doc.empty() || !docs) return 3;
        std::cout << argv[i] << '\t' << docs << '\t' << tokens << std::endl;
    }
}
