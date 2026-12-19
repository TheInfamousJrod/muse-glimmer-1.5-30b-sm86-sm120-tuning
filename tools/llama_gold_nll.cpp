#include "llama.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static enum ggml_type parse_type(const std::string & s) {
    if (s == "f16") return GGML_TYPE_F16;
    if (s == "bf16") return GGML_TYPE_BF16;
    if (s == "f32") return GGML_TYPE_F32;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    if (s == "q4_1") return GGML_TYPE_Q4_1;
    return GGML_TYPE_COUNT;
}

int main(int argc, char ** argv) {
    std::string model_path, tokens_file;
    std::string ctk = "f16", ctv = "f16", ctk_swa = "same", ctv_swa = "same";
    int ngl = 999;
    int n_ctx = 4096;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-m" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) tokens_file = argv[++i];
        else if (a == "-ctk" && i + 1 < argc) ctk = argv[++i];
        else if (a == "-ctv" && i + 1 < argc) ctv = argv[++i];
        else if (a == "--ctk-swa" && i + 1 < argc) ctk_swa = argv[++i];
        else if (a == "--ctv-swa" && i + 1 < argc) ctv_swa = argv[++i];
        else if (a == "-ngl" && i + 1 < argc) ngl = std::atoi(argv[++i]);
        else if (a == "-c" && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
    }
    if (model_path.empty() || tokens_file.empty()) {
        std::cerr << "Usage: llama-gold-nll -m <gguf> --tokens <file> [-ctk q4_1 -ctv q4_1 --ctk-swa f16 --ctv-swa f16 -ngl 999]\n";
        return 1;
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::cerr << "Failed to load model: " << model_path << "\n";
        return 2;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = n_ctx;
    cparams.n_ubatch = 512;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k = parse_type(ctk);
    cparams.type_v = parse_type(ctv);
    if (ctk_swa != "same") cparams.type_k_swa = parse_type(ctk_swa);
    if (ctv_swa != "same") cparams.type_v_swa = parse_type(ctv_swa);

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::cerr << "Failed to create context\n";
        llama_model_free(model);
        return 3;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::ifstream in(tokens_file);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string name;
        iss >> name;
        std::vector<llama_token> toks;
        int tid;
        while (iss >> tid) toks.push_back((llama_token)tid);
        if (toks.size() < 2) continue;

        llama_memory_clear(llama_get_memory(ctx), true);
        int n = (int)toks.size();
        llama_batch batch = llama_batch_init(n, 0, 1);
        batch.n_tokens = n;
        for (int i = 0; i < n; i++) {
            batch.token[i] = toks[i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (i < n - 1) ? 1 : 0;
        }
        int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            std::cerr << "llama_decode failed rc=" << rc << " on " << name << "\n";
            return 4;
        }

        // Output JSON line: {"name": "...", "rows": [[act_id, act_lp, top1_id, top1_lp], ...]}
        std::printf("{\"name\":\"%s\",\"rows\":[", name.c_str());
        for (int i = 0; i < n - 1; i++) {
            const float * logits = llama_get_logits_ith(ctx, i);
            float max_l = logits[0];
            int top1 = 0;
            for (int v = 1; v < n_vocab; v++) {
                if (logits[v] > max_l) {
                    max_l = logits[v];
                    top1 = v;
                }
            }
            double sum_exp = 0.0;
            for (int v = 0; v < n_vocab; v++) {
                sum_exp += std::exp((double)(logits[v] - max_l));
            }
            double lse = (double)max_l + std::log(sum_exp);
            int target = (int)toks[i + 1];
            double act_lp = (double)logits[target] - lse;
            double top_lp = (double)max_l - lse;
            if (i > 0) std::printf(",");
            std::printf("[%d,%.7f,%d,%.7f]", target, act_lp, top1, top_lp);
        }
        std::printf("]}\n");
        std::fflush(stdout);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
