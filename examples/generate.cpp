#include <filesystem>
#include <iostream>

#include "llm/model/model_loader.hpp"
#include "llm/runtime/generation.hpp"
#include "llm/runtime/tokenizer.hpp"

using namespace llm;

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: generate <model_dir> <prompt>\n";
        return 1;
    }

    const std::filesystem::path dir = argv[1];

    auto model = load_model(dir);
    Tokenizer tokenizer(dir / "tokenizer.model");

    auto tokens = tokenizer.encode(argv[2]);

    auto output = generate_greedy(model, tokens,
                                  {
                                      .max_new_tokens = 64,
                                  });

    std::cout << tokenizer.decode(output) << '\n';
}
