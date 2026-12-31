# Source and evidence index · c9b6480 working tree

Companion to [the pipeline](LLM_FULL_PIPELINE.md). Mechanical inventory before the new reports. Tracked working files only; no ignored downloads, Git objects or generated caches. Hash = first 12 hex characters of SHA-256 of local bytes, for change detection. Lines = Python splitlines; v10 = native BPE of whole source without added BOS/EOS, not chat cost. Symbols are navigation aids (Python top-level AST; approximate native column-zero definitions, not a complete call graph). A parsed file is not proof that its behavior was exercised.

950 tracked paths; 32 absent; 15 scope exclusions; 903 inspected (897 UTF-8 texts, 476,657 lines including fixtures and logs). 417 source files / 139,011 lines / 2,368,360 v10 tokens. 323 Python ASTs with 1,743 top-level definitions. Source extensions: .c, .cjs, .cpp, .cs, .cu, .cuh, .h, .js, .kt, .py, .sh, .swift.

Parse exceptions: []

## Absent locally

`AGENTS.md`, `MASTERPLAN_DATA.md`, `MASTERPLAN_DATA_175B.md`, `MASTERPLAN_DATA_230GB.md`, `PLAN.md`, `PLAN_180B_6LANG_ALL_LATEST.md`, `README.md`, `SESSION_HANDOFF_500M.md`, `bpe_v9.bin`, `config_492m.json`, `config_500m.json`, `config_527m.json`, `rl_data/ceiling_enja/stats.json`, `rl_data/ceiling_enja/train.jsonl`, `rl_data/rl_v9_50b/stats.json`, `rl_data/rl_v9_50b/v9_rl_hard_train.jsonl`, `running_commands/CODE11_RELEASE.md`, `running_commands/CORPUS_V8_INVENTORY.md`, `running_commands/GOOGLE_COLLAB_DPO.md`, `running_commands/GOOGLE_COLLAB_FULL_TRAINING.md`, `running_commands/GOOGLE_COLLAB_PRE-TRAINING.md`, `running_commands/GOOGLE_COLLAB_SFT.md`, `running_commands/GOOGLE_COLLAB_SFT_DPO.md`, `running_commands/KAGGLE_DPO.md`, `running_commands/KAGGLE_FULL_TRAINING.md`, `running_commands/KAGGLE_PRE-TRAINING.md`, `running_commands/KAGGLE_SFT.md`, `running_commands/KAGGLE_SFT_DPO.md`, `running_commands/LOCAL_V8_POSTTRAIN.md`, `running_commands/TYPESCRIPT_V8_RESUME.md`, `vocab_9/merges.txt`, `vocab_9/vocab.txt`

## Outside general model audit

`HACKING_PLAN.md`, `HACKING_PLAN_FETCH.md`, `scripts/audit_hacking_formats.py`, `scripts/compress_hacking_corpus.py`, `scripts/convert_hacking_raw_to_supported.py`, `scripts/curate_hacking_corpus.py`, `scripts/estimate_hacking_source_yield.py`, `scripts/fetch_cybersec_defensive_6lang_2026.py`, `scripts/fetch_hacking_offensive_security_2026.py`, `scripts/integrate_ctf_archives_6lang.py`, `scripts/integrate_cyberlab6l_into_180b.py`, `scripts/measure_hacking_adjacency_yield.py`, `scripts/pack_repos_topo_128k.py`, `scripts/rebalance_hacking_budget.py`, `scripts/tokenize_hacking_corpus.py`


## Root

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`.gitignore` | 57 | — | `c46771be3eb9` | —
`5D_PLAN.md` | 146 | — | `9ac29d174104` | —
`CLAUDE.md` | 77 | — | `8164503c1d7a` | —
`CLKT_BUGFIX_BACKLOG.md` | 238 | — | `f1d6c3ecba60` | —
`CMakeLists.txt` | 207 | — | `88de31f7d2cc` | —
`CROSSIC_PT_4D_PLAN.md` | 69 | — | `04dd8896e8ce` | —
`CROSS_LINGUAL.md` | 173 | — | `e44f52825647` | —
`CROSS_LINGUAL_EXECUTION_PLAN.md` | 207 | — | `fd204a282614` | —
`DEEP_SPECIFICATION.md` | 659 | — | `d8d478af79cd` | —
`GEMINI.md` | 77 | — | `8164503c1d7a` | —

## bpe

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`bpe/CMakeLists.txt` | 12 | — | `0668122595c3` | —
`bpe/bpe_tokenizer.cpp` | 1871 | 25895 | `59d97dbae579` | 74:build_byte_decoder, 85:pretokenize_whitespace, 133:BPEThreadPool::BPEThreadPool, 158:BPEThreadPool::~BPEThreadPool, 164:BPEThreadPool::submit, 169:BPEThreadPool::wait_all, 177:PairTracker::save, 187:PairTracker::load, 213:BPETrainer::BPETrainer, 222:decode_first_meaningful_byte, 251:BPETrainer::pair_min_freq, 290:BPETrainer::init_base_vocab, 321:utf8_seq_len, 329:cjk_script_class, 367:BPETrainer::pretokenize, 453:BPETrainer::load_corpus, 672:BPETrainer::build_pair_counts_parallel, 717:BPETrainer::build_word_index, 741:BPETrainer::apply_merge_and_update, 837:BPETrainer::apply_merge, 879:BPETrainer::update_pair_counts, 929:BPETrainer::render_progress, 961:BPETrainer::train, 1186:BPETrainer::load_seed_merges, 1215:BPETrainer::pause, 1219:BPETrainer::resume, 1230:BPETrainer::save_checkpoint, 1286:BPETrainer::load_checkpoint, 1352:BPETrainer::save, 1376:BPETrainer::load, 1425:write_i32, 1428:read_i32_checked, 1433:BPETrainer::save_binary, 1465:BPETrainer::load_binary, 1529:encode_chunk_common, 1570:encode_word_common, 1595:encode_text_common, 1652:BPETrainer::encode, 1659:BPETrainer::decode, 1685:BPETrainer::validate, 1698:BPETrainer::token_to_id, 1707:BPEEncoder::BPEEncoder, 1711:BPEEncoder::load_text, 1759:BPEEncoder::save_binary, 1784:BPEEncoder::load_binary, 1828:BPEEncoder::pretokenize, 1832:BPEEncoder::encode_chunk, 1836:BPEEncoder::encode_word, 1840:BPEEncoder::encode, 1845:BPEEncoder::decode, 1868:BPEEncoder::special_id
`bpe/bpe_tokenizer.h` | 284 | 3581 | `4e13a698c7d9` | —

## Root

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`bpe_v10.bin` | binary | — | `65cffc6e0e0e` | —
`config.ini` | 2 | — | `32b71a1605c5` | —
`config_1b.json` | 24 | — | `272d1df7cf94` | JSON dict
`config_1b_128k.json` | 24 | — | `42dc2c6b0ff3` | JSON dict
`config_pretrain.json` | 24 | — | `272d1df7cf94` | JSON dict
`config_proxy_120m.json` | 24 | — | `0761dd94492d` | JSON dict
`config_proxy_160m.json` | 24 | — | `f2cec1ebefbb` | JSON dict

## cuda

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`cuda/CMakeLists.txt` | 68 | — | `321232aaf408` | —
`cuda/attn_kernels.cuh` | 1202 | 21340 | `bad4339b01c7` | 45:attn_warp_sum, 52:attn_warp_max, 62:gqa_attn_fwd_ref_kernel, 169:gqa_attn_bwd_ref_kernel, 292:launch_gqa_attn_fwd_ref, 303:launch_gqa_attn_bwd_ref, 329:load_tile_dh64_vec8, 350:__launch_bounds__, 351:gqa_wmma_fwd_dh64_kernel, 568:gqa_bwd_preprocess_dh64_kernel, 601:__launch_bounds__, 602:gqa_wmma_bwd_dkv_dh64_kernel, 865:__launch_bounds__, 866:gqa_wmma_bwd_dq_dh64_kernel, 1098:launch_gqa_attn_fwd, 1115:attn_cast_f32_f16_kernel, 1124:launch_gqa_attn_bwd_fp16, 1195:launch_gqa_attn_bwd
`cuda/ce_embed_kernels.cuh` | 729 | 11290 | `79b0472cc7e2` | 12:ce_online_softmax_combine, 33:ce_online_softmax_update, 50:ce_zero_row_fp16, 88:ce_fwd_bwd_kernel, 269:launch_ce_fwd_bwd_scaled, 283:launch_ce_fwd_only, 293:launch_ce_fwd_bwd, 303:scale_inplace_fp16_vec8_kernel, 324:scale_inplace_fp16_kernel, 331:launch_scale_fp16, 346:scale_inplace_f32_kernel, 353:launch_scale_f32, 362:clamp_inplace_fp16_kernel, 371:launch_clamp_fp16, 385:embed_scatter_add_vec8_kernel, 413:embed_scatter_add_warp_scalar_kernel, 433:launch_embed_scatter_add, 449:f32_to_f16_vec4_kernel, 470:f32_to_f16_add_kernel, 476:launch_f32_to_f16, 491:launch_cast_f32_f16, 496:f16_to_f32_seed_vec4_kernel, 517:f16_to_f32_seed_kernel, 523:launch_f16_to_f32_seed, 538:f32_add_vec4_kernel, 553:f32_add_kernel, 558:launch_f32_add, 575:l2_norm_sq_fp16_kernel, 592:launch_l2_norm_sq, 600:count_nan_inf_kernel, 636:launch_count_nan_inf, 650:launch_count_nan_inf_accum, 662:atomicMin_f32, 672:atomicMax_f32, 683:min_max_init_kernel, 688:min_max_fp16_kernel, 718:launch_min_max_fp16
`cuda/cuda_allocator.h` | 149 | 1824 | `a728cc588a55` | —
`cuda/cuda_autograd.cu` | 72 | 1317 | `22578fe42cb7` | 16:init_grads, 47:training_backward, 63:flash_attention
`cuda/cuda_autograd.h` | 82 | 1110 | `7aadd8c8db8e` | 49:training_forward, 58:training_backward, 67:backward_with_checkpointing, 78:init_params
`cuda/cuda_context.cu` | 409 | 5668 | `8baa32325204` | 28:CudaContext::init, 167:CudaContext::get_rmsnorm_bwd_scratch, 204:CudaContext::copy_h2d_async, 227:CudaContext::acquire_gemm_ptr_slot, 242:CudaContext::release_gemm_ptr_slot, 251:CudaContext::stage_loss_d2h_async, 279:CudaContext::wait_loss_ready, 288:CudaContext::sync, 292:CudaContext::sync_compute, 296:CudaContext::get_memory_info, 304:CudaContext::free_unused, 312:CudaContext::destroy, 405:CudaContext::~CudaContext
`cuda/cuda_context.h` | 119 | 1725 | `ccc57dfde5e6` | 113:sync, 114:sync_compute, 115:memory_free, 116:memory_total, 117:memory_used
`cuda/cuda_ddp.h` | 440 | 6376 | `560bb67399bf` | 72:state, 77:rank, 78:world_size, 79:is_main, 82:resolve_nccl_id_file, 97:wait_compute_on_nccl_stream, 108:init_from_env, 128:init, 173:device_for_rank, 193:init_nccl, 272:shutdown, 331:allreduce_act, 339:allreduce_fp16, 344:allreduce_fp32, 352:allreduce_grads, 368:sync, 373:allreduce_scalar_max, 387:allreduce_u64_sum, 402:allreduce_scalar_sum, 416:average_grad, 431:broadcast
`cuda/cuda_dtype.h` | 172 | 2257 | `a191328f2bce` | 41:f16_bits_to_f32, 72:f32_to_f16_bits, 106:act2float, 129:float2act, 162:act_add, 166:act_mul, 170:act_sqrt
`cuda/cuda_fp8.cu` | 569 | 8975 | `bb52fe00b472` | 42:clear_fp8_algo_cache, 44:matmul_fp8_into, 57:__align__, 61:__align__, 65:safe_abs_finite, 73:compute_fp8_scales, 89:fp8_absmax_kernel, 138:static_assert, 142:fp8_quantize_scalar, 160:fp8_quantize_kernel, 196:fp8_quantize_transpose_kernel, 232:launch_fp8_absmax, 241:launch_fp8_quantize, 355:fp8_out_cu_dtype, 364:ensure_fp8_gemm_output, 382:clear_fp8_algo_cache, 387:matmul_fp8_into
`cuda/cuda_kernels.cu` | 1885 | 27809 | `1865b4e53311` | 14:warp_reduce_sum, 24:block_reduce_sum, 44:block_reduce_sum_u32, 59:rms_norm_forward_d64_kernel, 113:rms_norm_forward_vec8_kernel, 176:rms_norm_forward_kernel, 214:rms_norm_fused_kernel_forward, 250:fused_add_rms_norm_forward_vec8_kernel, 320:fused_add_rms_norm_forward_scalar_kernel, 361:fused_add_rms_norm_kernel_forward, 391:rms_norm_backward_single_row_kernel, 426:rms_norm_backward_stage1_d64_kernel, 516:rms_norm_backward_stage1_vec8_kernel, 591:rms_norm_backward_stage1_reg_kernel, 659:rms_norm_backward_stage1_large_kernel, 702:rms_norm_backward_stage2_kernel, 730:launch_rms_norm_backward_impl, 818:rms_norm_fused_kernel_backward, 830:rms_norm_fused_kernel_backward_add, 848:rope_vec8_kernel, 891:rope_scalar_kernel, 925:rope_fused_forward, 951:rope_fused_backward, 981:transpose_0213_vec8_kernel, 1000:transpose_0213_scalar_kernel, 1019:transpose_0213_fp16, 1045:silu, 1049:swiglu_forward_vec8_kernel, 1090:swiglu_forward_kernel, 1108:swiglu_fused_forward, 1128:swiglu_backward_vec8_kernel, 1183:swiglu_backward_kernel, 1206:swiglu_fused_backward, 1237:compute_inv_bias_corr, 1243:adamw_fused_vec4_kernel, 1312:adamw_fused_scalar_kernel, 1342:adamw_fused_update, 1378:multi_tensor_grad_norm_nan_kernel, 1454:multi_tensor_grad_norm_nan_launch, 1477:multi_tensor_adamw_kernel, 1602:multi_tensor_adamw_launch, 1632:fp16_to_fp32_vec4_kernel, 1647:fp16_to_fp32, 1652:fp16_to_fp32_kernel, 1666:fp32_to_fp16_vec4_kernel, 1685:fp32_to_fp16, 1690:fp32_to_fp16_kernel, 1707:add_fp16_vec8_kernel, 1728:add_fp16, 1733:elementwise_add_fp16, 1747:mul_fp16_vec8_kernel, 1768:mul_fp16, 1773:elementwise_mul_fp16, 1787:sqrt_fp16, 1792:elementwise_sqrt_fp16, 1806:embedding_gather_vec8_kernel, 1838:embedding_gather_warp_scalar_kernel, 1869:embedding_gather_forward
`cuda/cuda_kernels.cuh` | 167 | 2531 | `fbfef5298637` | 17:rms_norm_fused_kernel_forward, 26:fused_add_rms_norm_kernel_forward, 32:rms_norm_fused_kernel_backward, 43:rms_norm_fused_kernel_backward_add, 55:rope_fused_forward, 62:rope_fused_backward, 70:transpose_0213_fp16, 76:swiglu_fused_forward, 82:swiglu_fused_backward, 90:adamw_fused_update, 118:multi_tensor_grad_norm_nan_launch, 128:multi_tensor_adamw_launch, 145:embedding_gather_forward, 151:fp16_to_fp32_kernel, 153:fp32_to_fp16_kernel, 157:elementwise_add_fp16, 160:elementwise_mul_fp16, 163:elementwise_sqrt_fp16
`cuda/cuda_monitor.cu` | 205 | 2167 | `d2fb4d831c20` | 22:update_peak_mem, 36:nvml_init, 50:nvml_shutdown, 57:get_gpu_stats, 88:get_active_memory, 98:get_peak_memory, 103:get_gpu_utilization, 110:query_cuda_mem_info, 124:query_nvidia_smi_util, 169:nvml_init, 172:nvml_shutdown, 174:get_gpu_stats, 186:get_active_memory, 193:get_peak_memory, 198:get_gpu_utilization, 202:timer_begin, 203:timer_end
`cuda/cuda_monitor.h` | 29 | 242 | `76718950edc8` | —
`cuda/cuda_ops.cu` | 1046 | 16644 | `46c38d2e151b` | 12:fill_fp16_kernel, 17:fill_f32_kernel, 22:fill_i32_kernel, 27:arange_i32_kernel, 32:arange_f32_kernel, 37:arange_act_kernel, 49:cu_dtype, 58:cu_compute, 63:zeros_like, 69:fill_ones_impl, 89:ones_like, 95:ones, 101:zeros, 107:arange, 126:astype, 151:ensure_gemm_output, 167:matmul_into, 213:matmul_pair_into, 279:matmul_triple_into, 353:matmul, 363:matmul_transb, 368:unpack_rmsnorm_dims, 388:rms_norm, 404:fused_add_rms_norm, 421:rms_norm_backward, 441:rms_norm_backward_add, 460:rope_inplace, 469:rope_backward_inplace, 479:swiglu, 492:swiglu_backward, 504:ops_online_softmax_combine, 524:ops_online_softmax_update, 541:ops_row_online_softmax_fp16, 615:ops_ce_loss_sum_online_kernel, 639:ops_ce_bwd_online_kernel, 716:cross_entropy_loss, 731:cross_entropy_backward, 743:embedding_forward, 755:sum_all, 777:adamw_step, 791:sum_reduce_fp16, 806:sum_reduce_f32, 821:sum_all_fp16_impl, 826:sum_all_f32_impl, 834:per_token_masked_lp_online_kernel, 864:reduce_seq_mean_lp_kernel, 917:masked_log_probs, 941:masked_log_probs_batch_into, 963:masked_log_probs_batch, 971:scale_fp16_vec8_kernel, 991:scale_fp16_kernel, 998:scale_f32_inplace_kernel, 1005:scale_fp16, 1027:scale_f32, 1044:sum_all_fp16
`cuda/cuda_ops.h` | 116 | 2315 | `5e40f5e828a7` | 20:matmul_into, 27:matmul_fp8_into, 32:matmul_pair_into, 37:matmul_triple_into, 42:matmul, 47:rms_norm, 50:fused_add_rms_norm, 54:rms_norm_backward, 59:rms_norm_backward_add, 64:rope_inplace, 68:rope_backward_inplace, 73:swiglu, 76:swiglu_backward, 81:cross_entropy_loss, 84:cross_entropy_backward, 89:masked_log_probs, 93:masked_log_probs_batch_into, 96:masked_log_probs_batch, 110:adamw_step
`cuda/cuda_tensor.h` | 407 | 5241 | `617d6eda7ba9` | 44:dtype_size, 55:dtype_name, 327:view, 358:reshape, 363:slice_rows_2d, 401:CudaTensor::fill_zero
`cuda/grad_check.cu` | 3354 | 67758 | `73bff878b139` | 56:dev_f32, 63:dev_f32_empty, 70:host_f32, 76:dev_f16, 85:dev_f16_empty, 92:host_f16, 101:check_vec, 136:test_reducer_exact, 188:rmsnorm_fwd_host, 199:test_rmsnorm_backward, 297:test_swiglu_backward, 360:test_rope_transpose, 398:test_rmsnorm_bwd_phase1_multishape, 529:test_arena_scope_and_matmul_into, 616:test_pinned_async_h2d_d2h_staging, 656:test_fused_add_rmsnorm_fwd_bwd, 732:test_vectorized_embedding_gather_and_scatter, 790:test_vectorized_rope_swiglu_transpose, 898:test_multi_tensor_fused_optimizer, 1076:test_phase3_online_softmax_ce, 1220:test_phase3_masked_log_probs, 1300:test_phase3_gemm_accum_and_batched, 1408:test_phase3_end_to_end_gqa_step, 1748:test_phase4_wmma_flash_attn_gqa, 1882:test_opt1_chunked_ce_and_zloss, 2042:test_opt1_activation_checkpointing_parity, 2214:test_opt1_grad_accum_parity, 2372:test_opt2_swa_docmask_posrope, 2539:test_opt3_muon_hybrid_optimizer, 2700:test_opt5_fp8_cublaslt_gemm, 2917:test_audit_phase1_2_regressions, 3299:main

## deploy_bundles

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`deploy_bundles/Mode_A/README_DEPLOY.md` | 46 | — | `2ba785aaae22` | —
`deploy_bundles/Mode_A/deploy.sh` | 506 | 10615 | `5b1fa1963894` | —
`deploy_bundles/Mode_A/gpu_benchmarks.md` | 144 | — | `21ae665869cf` | —
`deploy_bundles/Mode_A/remote/remote.sh` | 544 | 13057 | `4876c0e1b1f0` | —
`deploy_bundles/Mode_A/tools/gpu_info.py` | 224 | 4107 | `b044a9e38a3a` | 30:norm, 34:cuda_min, 47:cuda_max, 52:fit, 62:load, 81:find, 102:note, 110:cmd_list, 127:cmd_show, 153:cmd_arch, 158:fetch, 172:cmd_refresh, 212:main
`deploy_bundles/Mode_A/tools/gpu_table.tsv` | 92 | — | `0ade5ce00948` | —
`deploy_bundles/Mode_A/tools/market_scan.py` | 156 | 2720 | `b43946fe9782` | 46:est_tps, 53:api_key, 65:asks, 74:filter_ok, 101:main
`deploy_bundles/Mode_A/tools/patch_source.py` | 249 | 4145 | `cd5b331c8487` | 24:die, 29:sub_once, 56:patch_train_cuda, 117:patch_upload, 153:iter_tree, 166:main
`deploy_bundles/Mode_A/tools/summarize_speed.py` | 67 | 1486 | `71e34c341621` | —
`deploy_bundles/Mode_A/tools/vast_rent.py` | 383 | 6597 | `32a829aba85b` | 60:die, 65:http, 82:read_env, 94:write_env, 113:est_tps, 122:fmt_tok, 130:fetch_offers, 154:offer_view, 171:tcp_ok, 179:main

## docs

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`docs/ALGORITMA_END_TO_END.md` | 195 | — | `85a7395599b5` | —
`docs/DATA_MASTERPLAN_1T_TO_1_65T.md` | 117 | — | `1ac6c59235fc` | —
`docs/GLOBAL_SCIENCES_AND_LANGUAGES_DATA_CATALOG.md` | 127 | — | `64fa5b8a4b99` | —
`docs/QUANTIZATION_PLAN.md` | 341 | — | `b3cf373fa5d5` | —
`docs/SLM_COMPARISON_TABLES.md` | 207 | — | `ac9474b97e22` | —
`docs/SLM_SUPPORTING_PAPERS.md` | 321 | — | `ed87b7cbabc8` | —
`docs/algoritma/01-bpe.md` | 41 | — | `319c02ace2b2` | —
`docs/algoritma/02-pre-training.md` | 48 | — | `f4dd893911b7` | —
`docs/algoritma/03-sft.md` | 55 | — | `0288b93e1589` | —
`docs/algoritma/04-dpo.md` | 54 | — | `0478e1422230` | —
`docs/algoritma/05-inferensi.md` | 65 | — | `6ab556d2d6c9` | —
`docs/manual_calc/build_manual.py` | 422 | 7491 | `31575dbe11c3` | 30:f5, 34:num, 38:tint, 47:table, 69:mat, 83:vec, 88:box, 92:human, 96:dev, 100:formula, 104:warn, 108:code, 112:fold, 116:sec, 121:sub, 125:tokname, 129:svg_chart, 213:run_exp, 262:toks_to_text, 270:backward_one, 363:adam_trace, 397:font_css
`docs/manual_calc/fonts/Inter-latin.woff2` | binary | — | `c940764593d0` | —
`docs/manual_calc/fonts/JetBrainsMono-latin-ext.woff2` | binary | — | `9c38cb2d0d2d` | —
`docs/manual_calc/fonts/JetBrainsMono-latin.woff2` | binary | — | `2c32b9b3ee35` | —
`docs/manual_calc/fonts/SpaceGrotesk-latin.woff2` | binary | — | `a0d054c4af55` | —
`docs/manual_calc/manual_calc.html` | 975 | — | `2a9a099bc2e9` | —
`docs/manual_calc/sec_a.py` | 555 | 13302 | `f7fc9efda0d6` | 8:setup, 15:kind_of, 27:chip, 32:chunk_trace, 63:chips, 67:raw_hex, 71:cells, 87:lab_pos, 95:s0, 137:s1, 180:s2, 267:s3, 308:s4, 339:p_gamma, 346:s5, 531:s6
`docs/manual_calc/sec_b.py` | 376 | 11573 | `e5fa37f201c6` | 10:setup, 15:v5, 22:s7, 138:s8, 194:s9, 216:s10, 254:fwd_trained, 261:s11, 297:s12, 346:s13
`docs/manual_calc/sections.py` | 198 | 6889 | `66772b6e0a85` | 133:interactive_data, 155:build_all
`docs/manual_calc/sim.py` | 373 | 5323 | `ef8192200f26` | 51:glyph_bytes, 55:show_tok, 67:encode_full, 75:mask_repo_old, 90:mask_repo_new, 107:Mini, 130:rms, 137:rms_bwd, 142:rope, 158:forward, 199:loss_grad, 270:sched, 281:train, 302:generate, 364:build_scenario
`docs/manual_calc/verify_browser.py` | 99 | 1794 | `28823b4289c0` | —
`docs/manual_calc/verify_engine.py` | 73 | 1179 | `a0da03dccace` | —
`docs/manual_calc/web/README.md` | 66 | — | `5ee210bc6375` | —
`docs/manual_calc/web/app.css` | 60 | — | `d28f01e48fb1` | —
`docs/manual_calc/web/app.js` | 436 | 21045 | `04fbd812db3d` | —
`docs/manual_calc/web/engine.js` | 351 | 9241 | `5e2e9aaef4fb` | —
`docs/manual_calc/web/verify_engine.js` | 43 | 1186 | `3979a29a35ad` | —

## eval_data

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`eval_data/clkt/dev_probes.jsonl` | 6 | — | `237dbd5d7967` | 6 records
`eval_data/clkt/evidence_qa_6lang.jsonl` | 6 | — | `964aee061540` | 6 records
`eval_data/clkt/fixtures/manual_fictional_facts.jsonl` | 18 | — | `79308c306f28` | 18 records
`eval_data/clkt/fixtures/pilot_30dir_pairs.jsonl` | 20 | — | `1cf6f52c60fa` | 20 records
`eval_data/clkt/probes.jsonl` | 12 | — | `890666bb541e` | 12 records
`eval_data/clkt/test_probes.jsonl` | 6 | — | `2698a4f91499` | 6 records
`eval_data/clkt/unseen.jsonl` | 6 | — | `a6d52a32da97` | 6 records
`eval_data/domain_6lang_eval.jsonl` | 360 | — | `6ca5bc35a504` | 360 records
`eval_data/humaneval.jsonl` | 164 | — | `bd663709db93` | 164 records
`eval_data/kftt_heldout_enja.jsonl` | 1000 | — | `4eeff1b6f25a` | 1000 records
`eval_data/mbpp_heldout.jsonl` | 497 | — | `5618d088468e` | 497 records
`eval_data/mgsm_ja_test.jsonl` | 250 | — | `299dd54d10eb` | 250 records
`eval_data/multilingual_reasoning_6lang.jsonl` | 90 | — | `e661e9d2e9e5` | 90 records
`eval_data/ntp_6lang_domains.jsonl` | 48 | — | `3c82c834fcba` | 48 records
`eval_data/retention_6lang_heldout.jsonl` | 72 | — | `0b89cc53f9ec` | 72 records

## infer_cpp

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`infer_cpp/CMakeLists.txt` | 33 | — | `cb97043402b9` | —

## labse_bpe_colab

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`labse_bpe_colab/README.md` | 71 | — | `9ec3b65fedd2` | —
`labse_bpe_colab/bpe/bpe_tokenizer.cpp` | 1871 | 25895 | `59d97dbae579` | 74:build_byte_decoder, 85:pretokenize_whitespace, 133:BPEThreadPool::BPEThreadPool, 158:BPEThreadPool::~BPEThreadPool, 164:BPEThreadPool::submit, 169:BPEThreadPool::wait_all, 177:PairTracker::save, 187:PairTracker::load, 213:BPETrainer::BPETrainer, 222:decode_first_meaningful_byte, 251:BPETrainer::pair_min_freq, 290:BPETrainer::init_base_vocab, 321:utf8_seq_len, 329:cjk_script_class, 367:BPETrainer::pretokenize, 453:BPETrainer::load_corpus, 672:BPETrainer::build_pair_counts_parallel, 717:BPETrainer::build_word_index, 741:BPETrainer::apply_merge_and_update, 837:BPETrainer::apply_merge, 879:BPETrainer::update_pair_counts, 929:BPETrainer::render_progress, 961:BPETrainer::train, 1186:BPETrainer::load_seed_merges, 1215:BPETrainer::pause, 1219:BPETrainer::resume, 1230:BPETrainer::save_checkpoint, 1286:BPETrainer::load_checkpoint, 1352:BPETrainer::save, 1376:BPETrainer::load, 1425:write_i32, 1428:read_i32_checked, 1433:BPETrainer::save_binary, 1465:BPETrainer::load_binary, 1529:encode_chunk_common, 1570:encode_word_common, 1595:encode_text_common, 1652:BPETrainer::encode, 1659:BPETrainer::decode, 1685:BPETrainer::validate, 1698:BPETrainer::token_to_id, 1707:BPEEncoder::BPEEncoder, 1711:BPEEncoder::load_text, 1759:BPEEncoder::save_binary, 1784:BPEEncoder::load_binary, 1828:BPEEncoder::pretokenize, 1832:BPEEncoder::encode_chunk, 1836:BPEEncoder::encode_word, 1840:BPEEncoder::encode, 1845:BPEEncoder::decode, 1868:BPEEncoder::special_id
`labse_bpe_colab/bpe/bpe_tokenizer.h` | 284 | 3581 | `4e13a698c7d9` | —
`labse_bpe_colab/filter_parallel_labse.py` | 125 | 1773 | `a9b9babf6366` | 20:main
`labse_bpe_colab/kaggle_labse_filter.py` | 150 | 1994 | `4867d52019cf` | 30:_clean_field, 34:main
`labse_bpe_colab/pair_ok.py` | 83 | 1281 | `80bedb6cd81b` | 30:_length_bounds, 36:pair_ok
`labse_bpe_colab/requirements.txt` | 3 | — | `75efacd3cc67` | —
`labse_bpe_colab/setup.sh` | 22 | 326 | `99d06fad04df` | —
`labse_bpe_colab/tools/train_bpe.cpp` | 207 | 3436 | `fa63a2ad949b` | 68:usage, 81:collect, 101:main

## llm_data_pipeline

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`llm_data_pipeline/DATA_PIPELINE_EXTENSION.md` | 1070 | — | `911b5437385c` | —
`llm_data_pipeline/IMPLEMENTATION_PLAN.md` | 161 | — | `11d18b56a7c5` | —
`llm_data_pipeline/__init__.py` | 2 | 48 | `2a14be7655eb` | —
`llm_data_pipeline/acquisition/__init__.py` | 11 | 156 | `804d5fef64c8` | —
`llm_data_pipeline/acquisition/provenance.py` | 233 | 2471 | `06a1fd121a54` | 61:ProvenanceTracker
`llm_data_pipeline/acquisition/sources.py` | 462 | 4748 | `066b01c17742` | 24:register_source, 32:DataAcquisition, 103:BaseConnector, 138:FineWebEduConnector, 167:DCLMConnector, 194:WikipediaConnector, 221:ScientificConnector, 248:NewsConnector, 274:TheStackV2Connector, 308:MathConnector, 349:CC100Connector, 378:CulturaXConnector, 407:MC4Connector, 436:MedicalConnector
`llm_data_pipeline/binary_dataset/__init__.py` | 11 | 105 | `4ddc7a91d5bb` | —
`llm_data_pipeline/binary_dataset/index_builder.py` | 130 | 1514 | `e69c7cb305f9` | 24:IndexBuilder
`llm_data_pipeline/binary_dataset/shard_writer.py` | 191 | 2294 | `9a4c0aeb4108` | 23:ShardWriter
`llm_data_pipeline/cleaning/__init__.py` | 13 | 161 | `62e90105bc63` | —
`llm_data_pipeline/cleaning/boilerplate_detector.py` | 152 | 1562 | `591492409dc0` | 32:BoilerplateDetector
`llm_data_pipeline/cleaning/text_repair.py` | 179 | 2129 | `e01f0487667e` | 55:TextRepairer
`llm_data_pipeline/cleaning/web_artifact_removal.py` | 255 | 3618 | `91657447e2fa` | 70:WebArtifactRemover
`llm_data_pipeline/common/__init__.py` | 61 | 582 | `c836fc2af756` | 10:load_jsonl, 20:write_jsonl, 27:ensure_dir, 32:generate_doc_id, 37:file_blake3, 50:file_sha256, 59:text_sha256
`llm_data_pipeline/common/clkt_schema.py` | 461 | 5807 | `81e2e7209823` | 163:normalize_text_nfc, 171:normalize_key_part, 176:normalize_lang, 192:canonical_json_bytes, 197:stable_sha256, 207:file_sha256, 220:length_bucket, 229:map_domain_to_budget, 235:FactKey, 276:make_group_id, 280:make_record_id, 300:RecordMeta, 328:Exposure, 351:TokenCounters, 363:count_sequence_tokens, 395:validate_record, 450:collect_tw_overrides, 455:compute_run_fingerprint
`llm_data_pipeline/configs/clkt_180b.json` | 37 | — | `71426283b81d` | JSON dict
`llm_data_pipeline/configs/clkt_180b_crossicpt.json` | 46 | — | `37eb0d1e4b2e` | JSON dict
`llm_data_pipeline/configs/clkt_220b.json` | 37 | — | `53385efc955b` | JSON dict
`llm_data_pipeline/configs/clkt_220b_crossicpt.json` | 46 | — | `e64636d5108b` | JSON dict
`llm_data_pipeline/configs/pretrain.yaml` | 440 | — | `4bcdcc4b33d5` | —
`llm_data_pipeline/configs/pretrain_enja.yaml` | 402 | — | `02f61e7ed702` | —
`llm_data_pipeline/contamination/__init__.py` | 16 | 203 | `b3182c20c270` | —
`llm_data_pipeline/contamination/benchmark_loader.py` | 320 | 3974 | `da38aa9e7ec5` | 57:BenchmarkLoader
`llm_data_pipeline/contamination/contamination_report.py` | 115 | 1364 | `3ffdd8369ea6` | 17:ContaminationReporter
`llm_data_pipeline/contamination/ngram_detector.py` | 149 | 1792 | `77bfa6ebd838` | 22:NgramContaminationDetector
`llm_data_pipeline/data_registry.py` | 163 | 2017 | `d44228da6a24` | 24:init_db, 52:register_dataset, 69:update_download_status, 80:list_datasets, 100:get_stats, 111:verify_checksum, 119:main
`llm_data_pipeline/deduplication/__init__.py` | 20 | 287 | `92347b32d7bf` | —
`llm_data_pipeline/deduplication/exact_dedup.py` | 74 | 754 | `c1b5f98dda9e` | 13:ExactDeduplicator
`llm_data_pipeline/deduplication/minhash_dedup.py` | 183 | 1999 | `c4973aa60bea` | 17:MinHashDeduplicator
`llm_data_pipeline/deduplication/paragraph_dedup.py` | 105 | 1245 | `8adbae6c9b63` | 15:ParagraphDeduplicator
`llm_data_pipeline/deduplication/suffix_array_dedup.py` | 144 | 1552 | `0fd4b03b1f5e` | 21:SuffixArrayDeduplicator
`llm_data_pipeline/dpo/__init__.py` | 5 | 78 | `894e944994fa` | —
`llm_data_pipeline/dpo/dpo_builder.py` | 59 | 694 | `a56e4f27755c` | 16:generate_pair, 25:main
`llm_data_pipeline/extraction/__init__.py` | 4 | 45 | `3e8c49520cd0` | —
`llm_data_pipeline/extraction/normalizer.py` | 184 | 2254 | `f77ec0931256` | 54:TextNormalizer
`llm_data_pipeline/extraction/text_extractor.py` | 308 | 3743 | `3a571f57caa8` | 29:TextExtractor
`llm_data_pipeline/extraction/validator.py` | 209 | 2271 | `daa5409bd59a` | 22:FileValidator
`llm_data_pipeline/filtering/__init__.py` | 13 | 149 | `7aee734b4455` | —
`llm_data_pipeline/filtering/composition_filter.py` | 176 | 2509 | `5ebac792a73d` | 59:CompositionFilter
`llm_data_pipeline/filtering/length_filter.py` | 111 | 1591 | `bf3a2efb570c` | 17:LengthFilter
`llm_data_pipeline/filtering/repetition_filter.py` | 147 | 2027 | `93d6e6c785de` | 17:RepetitionFilter
`llm_data_pipeline/inspect_data.py` | 157 | 1968 | `bb24056c4470` | 38:main
`llm_data_pipeline/inspection/__init__.py` | 8 | 109 | `14804356d947` | —
`llm_data_pipeline/inspection/corpus_inspector.py` | 558 | 7319 | `0e576797273c` | 27:_safe_relpath, 34:CorpusInspector
`llm_data_pipeline/inspection/dpo_inspector.py` | 244 | 2928 | `19371defb923` | 22:_safe_relpath, 29:_as_str, 33:DPOInspector
`llm_data_pipeline/inspection/report_writer.py` | 187 | 2768 | `e2d5f033682a` | 11:ReportWriter
`llm_data_pipeline/inspection/sft_inspector.py` | 457 | 6292 | `0d521ac99d48` | 35:_safe_relpath, 42:_has_untagged_code_fence, 69:SFTInspector
`llm_data_pipeline/language_id/__init__.py` | 11 | 131 | `bfab79b652a5` | —
`llm_data_pipeline/language_id/classifier.py` | 367 | 4094 | `cd0ed610a3ae` | 55:LanguageClassifier
`llm_data_pipeline/mixing/__init__.py` | 13 | 168 | `3c9dcc7a8d9a` | —
`llm_data_pipeline/mixing/crosslingual.py` | 570 | 8089 | `50b5c67713f0` | 40:extract_canonical_numbers, 46:check_numbers_preserved, 53:valid_edges, 91:choose_edge, 123:rotate_interleaved_order, 146:render_pair, 197:render_interleaved, 224:_count_tokens, 233:crossic_pt_phase_spec, 259:split_text_semantic_chunks, 329:render_crossic_pt_chunks, 434:check_split_integrity, 452:write_indexed_shard, 541:read_indexed_record, 561:compute_direction_deficits
`llm_data_pipeline/mixing/curriculum.py` | 199 | 2487 | `71b414444753` | 19:CurriculumPhase, 62:CurriculumScheduler
`llm_data_pipeline/mixing/domain_proportions.py` | 193 | 2258 | `182cbb32f51d` | 60:DomainProportionMixer
`llm_data_pipeline/mixing/upsampling.py` | 104 | 1238 | `d8f4b5e5bd2b` | 25:DomainUpsampler
`llm_data_pipeline/monitoring/__init__.py` | 1 | 16 | `260b8ac6b247` | —
`llm_data_pipeline/monitoring/stage_metrics.py` | 222 | 2648 | `2ade59f8bcc3` | 20:StageMetrics, 93:PipelineMonitor
`llm_data_pipeline/multimodal_runner.py` | 152 | 2010 | `75fdf0ff41a6` | 19:run_cmd, 29:mode_download, 74:mode_llm, 79:mode_vision, 91:mode_voice, 103:mode_sft, 108:mode_dpo, 113:main
`llm_data_pipeline/pipeline_runner.py` | 664 | 8954 | `240c9b04dfab` | 33:PipelineRunner, 642:main
`llm_data_pipeline/provenance/__init__.py` | 13 | 131 | `ccc68c2d7287` | —
`llm_data_pipeline/provenance/lineage_tracker.py` | 4 | 32 | `166bd0fe9b02` | —
`llm_data_pipeline/quality_scoring/__init__.py` | 27 | 281 | `f18eaf854b1b` | —
`llm_data_pipeline/quality_scoring/composite.py` | 145 | 1714 | `4ef7ee90f219` | 24:CompositeQualityScorer
`llm_data_pipeline/quality_scoring/educational.py` | 161 | 1667 | `9e72ee662380` | 20:EducationalScorer
`llm_data_pipeline/quality_scoring/heuristic.py` | 242 | 3131 | `3654801157ed` | 23:HeuristicQualityScorer
`llm_data_pipeline/quality_scoring/model_based.py` | 162 | 1651 | `8bec71141b77` | 21:ModelBasedQualityClassifier
`llm_data_pipeline/requirements.txt` | 24 | — | `e6e6173d578a` | —
`llm_data_pipeline/safety/__init__.py` | 15 | 191 | `3d92b573ac71` | —
`llm_data_pipeline/safety/copyright_checker.py` | 212 | 2947 | `3451c852c7e8` | 65:CopyrightChecker
`llm_data_pipeline/safety/pii_detector.py` | 205 | 2822 | `d3ceff453b08` | 45:PIIDetector
`llm_data_pipeline/safety/secrets_detector.py` | 122 | 2170 | `f08e874e0ed5` | 51:SecretsDetector
`llm_data_pipeline/safety/toxic_classifier.py` | 215 | 3107 | `d4c393dcbd70` | 152:ToxicClassifier
`llm_data_pipeline/sft/__init__.py` | 6 | 92 | `7fabb13d2c9e` | —
`llm_data_pipeline/sft/sft_builder.py` | 81 | 1460 | `338d88fb7a9c` | 23:generate_example, 36:main
`llm_data_pipeline/smoke_test.py` | 241 | 3854 | `98911ef7c9bb` | 19:generate_synthetic_docs, 110:run_smoke_test, 232:main
`llm_data_pipeline/tokenization/__init__.py` | 11 | 111 | `0bdd554de982` | —
`llm_data_pipeline/tokenization/encoder.py` | 205 | 2359 | `e0e34aa90cc9` | 14:TokenizationEncoder
`llm_data_pipeline/tokenization/sequence_packer.py` | 184 | 2221 | `5d028fe4fd5e` | 17:SequencePacker
`llm_data_pipeline/vision/__init__.py` | 5 | 106 | `1f2549677f6d` | —
`llm_data_pipeline/vision/detection_connector.py` | 37 | 520 | `d7bb748d94e8` | 7:main
`llm_data_pipeline/vision/ocr_connector.py` | 47 | 686 | `fc9946d6fd79` | 7:main
`llm_data_pipeline/vision/siglip_connector.py` | 60 | 901 | `83d19ee68c80` | 8:download_laion, 16:download_coco, 22:download_flickr30k, 26:translate_coco_captions, 32:main
`llm_data_pipeline/vision/synthtext_cjk.py` | 251 | 3665 | `73d290d2f160` | 93:apply_augmentations, 118:generate_latin_image, 131:generate_japanese_image, 156:generate_korean_image, 163:generate_batch, 195:main
`llm_data_pipeline/voice/__init__.py` | 5 | 90 | `cf210f06f810` | —
`llm_data_pipeline/voice/asr_connector.py` | 46 | 780 | `db36a966c5ec` | 15:main
`llm_data_pipeline/voice/speaker_connector.py` | 40 | 665 | `a3c69c0bb126` | 7:main
`llm_data_pipeline/voice/ssl_connector.py` | 32 | 453 | `4b850f02d8ea` | 8:main
`llm_data_pipeline/voice/youtube_scraper.py` | 276 | 2908 | `d1de50849ad8` | 73:search_videos, 104:download_video, 135:parse_caption_srt, 176:compute_confidence, 189:main

## logs

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`logs/build_code_instruct.log` | 25 | — | `3ecb376248ce` | —
`logs/build_pretrain_corpus_v8.log` | 162 | — | `903175685cd8` | —
`logs/build_v11.log` | 19 | — | `61c050bce785` | —
`logs/clean_culturax_id.json` | 14 | — | `6488adf13fbb` | JSON dict
`logs/clean_culturax_id.log` | 7 | — | `8af0e4c42cfe` | —
`logs/clean_culturax_ja.json` | 14 | — | `3ee2bddf603a` | JSON dict
`logs/clean_culturax_ja.log` | 4 | — | `239ef8c76d92` | —
`logs/clean_enja.log` | 2 | — | `d7753986407c` | —
`logs/clean_mc4idextra.json` | 14 | — | `2b69f8d0e3bd` | JSON dict
`logs/clean_mc4idextra.log` | 6 | — | `e3ca727f4956` | —
`logs/clean_starcoder.json` | 12 | — | `92fcfd0afb62` | JSON dict
`logs/clean_starcoder.log` | 2 | — | `e8bb8fc933f1` | —
`logs/corpus_rebuild.log` | 211 | — | `1eb22f45ea35` | —
`logs/corpus_rebuild_v10.log` | 245 | — | `3c286f25158e` | —
`logs/corpus_rebuild_v11.log` | 247 | — | `05c74d752856` | —
`logs/corpus_rebuild_v9.log` | 177 | — | `30b993329911` | —
`logs/culturax_id_state.json` | 1 | — | `b5e4d20a102b` | JSON dict
`logs/culturax_ja_state.json` | 1 | — | `92edb1f688d8` | JSON dict
`logs/expand_facts_report.json` | 7 | — | `bd9a3dd61db1` | JSON dict
`logs/expand_wikidata_v2.log` | 82 | — | `44f36c39e227` | —
`logs/fact_injection_stats.json` | 19 | — | `eae961e2c9a4` | JSON dict
`logs/fetch_capadmin.log` | 31 | — | `db9b3f4cb7ad` | —
`logs/fetch_code2.log` | 13 | — | `c103e7aea1a2` | —
`logs/fetch_code_contests_state.json` | 6 | — | `addc5928031b` | JSON dict
`logs/fetch_code_langs.log` | 85 | — | `47fa5156cb91` | —
`logs/fetch_code_rest.log` | 9 | — | `3aeec06e76e1` | —
`logs/fetch_csn_go_state.json` | 6 | — | `53bc405f1ead` | JSON dict
`logs/fetch_csn_java_state.json` | 6 | — | `1e987fe29821` | JSON dict
`logs/fetch_csn_javascript_state.json` | 6 | — | `c02b1dffd53d` | JSON dict
`logs/fetch_csn_php_state.json` | 6 | — | `3cdec7d76e29` | JSON dict
`logs/fetch_csn_ruby_state.json` | 6 | — | `06fc4590e1d6` | JSON dict
`logs/fetch_culturax_id.log` | 27 | — | `834305fac457` | —
`logs/fetch_culturax_ja.log` | 12 | — | `18696ab12735` | —
`logs/fetch_enid.log` | 10 | — | `9e74451481ad` | —
`logs/fetch_finemath.log` | 48 | — | `2ce02bf18ee8` | —
`logs/fetch_gh_javascript_state.json` | 6 | — | `519f30218b59` | JSON dict
`logs/fetch_jaid.log` | 21 | — | `bf96a2b7d267` | —
`logs/fetch_js.log` | 10 | — | `66e762b0dc4e` | —
`logs/fetch_kstack.log` | 12 | — | `2b0e77346f27` | —
`logs/fetch_kstack_kotlin_state.json` | 6 | — | `d3f17de92a17` | JSON dict
`logs/fetch_nllb_enid.log` | 8 | — | `105c2f5ebc2c` | —
`logs/fetch_openwebmath.log` | 29 | — | `ceaaa056779b` | —
`logs/fetch_openwebmath_state.json` | 6 | — | `458042d64a37` | JSON dict
`logs/fetch_par_ccmatrix_state.json` | 6 | — | `9d07ae4636b2` | JSON dict
`logs/fetch_par_news_state.json` | 6 | — | `ed0605797c2e` | JSON dict
`logs/fetch_par_opus100_state.json` | 6 | — | `9768b0b7fd94` | JSON dict
`logs/fetch_par_subs_state.json` | 6 | — | `38ea43dde338` | JSON dict
`logs/fetch_par_talks_state.json` | 6 | — | `3037badf7fc9` | JSON dict
`logs/fetch_par_tatoeba_state.json` | 6 | — | `e1111db65ad2` | JSON dict
`logs/fetch_par_wikimatrix_state.json` | 6 | — | `93abc54a17f9` | JSON dict
`logs/fetch_parallel.log` | 595 | — | `0ec15bb24ed5` | —
`logs/fetch_rosetta_state.json` | 6 | — | `e79c3a069bdb` | JSON dict
`logs/fetch_starcoder_extra.log` | 57 | — | `197e4b5fd13b` | —
`logs/fetch_tier1.log` | 40 | — | `a4a8bc1ec675` | —
`logs/filter_enid.log` | 10 | — | `87d56869610d` | —
`logs/filter_enid_final.log` | 11 | — | `1c275fd03982` | —
`logs/filter_jaid.log` | 6 | — | `4f98d9c75f34` | —
`logs/filter_labse.log` | 1025 | — | `dc287e8f395a` | —
`logs/finalize_v9.log` | 3 | — | `acc1199b12a2` | —
`logs/gate_a_audit.json` | 261 | — | `67204719457a` | JSON dict
`logs/gate_a_partial.json` | 85 | — | `43e8bbb24f92` | JSON dict
`logs/gate_a_rest.json` | 124 | — | `360af5cdb4ba` | JSON dict
`logs/gate_d_audit.json` | 23 | — | `6a77983e8083` | JSON dict
`logs/gate_e_audit.json` | 94 | — | `f9b2af27542f` | JSON dict
`logs/gen_facts.log` | 15 | — | `deb3ebbbe644` | —
`logs/lid_download.log` | 0 | — | `e3b0c44298fc` | —
`logs/mixed_bucket_stats.json` | 18 | — | `3d7860c62bd9` | JSON dict
`logs/parallel_filter_en_id.json` | 56 | — | `50dd723ba59a` | JSON dict
`logs/parallel_filter_ja_id.json` | 16 | — | `9f9468f4735d` | JSON dict
`logs/pretrain_clean_report.json` | 71 | — | `6b1d26cd47e7` | JSON dict
`logs/pretrain_clean_report.state.json` | 65 | — | `df5c8b4e1544` | JSON dict
`logs/pretrain_corpus_audit.json` | 380 | — | `4fdcce9b0e06` | JSON dict
`logs/pretrain_corpus_build.json` | 665 | — | `c20791ad8bed` | JSON dict
`logs/refetch_code.log` | 61 | — | `93eae77f5796` | —
`logs/regen_facts.log` | 7 | — | `953d5f44106f` | —
`logs/starcoder_extra_state.json` | 1 | — | `dbdfb6de0e31` | JSON dict
`logs/tier1_audit.json` | 12216 | — | `8720bf3ef4f6` | JSON dict
`logs/tier1_fetch_report.json` | 23 | — | `5b6c421e1f49` | JSON dict
`logs/tier1_id_leak_candidates.json` | 1477 | — | `2a2aa3ab2fd0` | JSON list
`logs/train_bpe_v8.log` | 1638 | — | `0e31bdba43b3` | —
`logs/train_bpe_v9.log` | 1659 | — | `a3f24b76e1cd` | —
`logs/translation_bank_stats.json` | 17 | — | `7885492833d9` | JSON dict
`logs/translation_tri_stats.json` | 30 | — | `e391f80a00eb` | JSON dict

## mobile

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`mobile/README.md` | 201 | — | `5fe804ab068d` | —
`mobile/android/BpeTokenizer.kt` | 291 | 3814 | `e5a495eff1e2` | —
`mobile/android/LlamaBridge.kt` | 136 | 1716 | `3fba9dd6ff78` | —
`mobile/android/llama_jni.cpp` | 176 | 2381 | `a94822ef7bc1` | 36:as_session, 43:Java_com_example_trilingual_LlamaBridge_nativeInit, 48:Java_com_example_trilingual_LlamaBridge_nativeLoad, 91:Java_com_example_trilingual_LlamaBridge_nativeBeginPrompt, 134:Java_com_example_trilingual_LlamaBridge_nativeNextToken, 158:Java_com_example_trilingual_LlamaBridge_nativeIsEog, 168:Java_com_example_trilingual_LlamaBridge_nativeFree
`mobile/ios/BpeTokenizer.swift` | 303 | 3871 | `777e60ed7ad5` | —
`mobile/ios/LlamaRunner.swift` | 214 | 2659 | `afc469b3222b` | —
`mobile/tokenizer_test_vectors.json` | 367 | — | `a5932ced1fcc` | JSON dict

## results

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`results/baseline_facts_ckpt_multiskill.json` | 126 | — | `c81f0efbcec0` | JSON dict
`results/clkt/p0_smoke/inv1/directions.csv` | 32 | — | `415176d0c7c3` | —
`results/clkt/p0_smoke/inv1/inventory.json` | 208 | — | `b9aff4dbcdbc` | JSON dict
`results/clkt/p0_smoke/inv1/quarantine.jsonl` | 0 | — | `e3b0c44298fc` | 0 records
`results/clkt/p0_smoke/inv2/directions.csv` | 32 | — | `415176d0c7c3` | —
`results/clkt/p0_smoke/inv2/inventory.json` | 208 | — | `b9aff4dbcdbc` | JSON dict
`results/clkt/p0_smoke/inv2/quarantine.jsonl` | 0 | — | `e3b0c44298fc` | 0 records
`results/clkt/p0_smoke/run1.json` | 53 | — | `ae2e40bc8a4d` | JSON dict
`results/clkt/p0_smoke/run2.json` | 53 | — | `ae2e40bc8a4d` | JSON dict
`results/clkt/p1_audit.json` | 53 | — | `009dd3155b90` | JSON dict
`results/clkt/pilot_4k/pilot_A_seed42/corpus/arabic/general_filler.txt` | 200 | — | `42415f56e88b` | —
`results/clkt/pilot_4k/pilot_A_seed42/corpus/chinese/general_filler.txt` | 200 | — | `30c401f66eea` | —
`results/clkt/pilot_4k/pilot_A_seed42/corpus/english/general_filler.txt` | 200 | — | `4f977e72677d` | —
`results/clkt/pilot_4k/pilot_A_seed42/corpus/facts/arabic/source.txt` | 4 | — | `55a30029ef8b` | —
`results/clkt/pilot_4k/pilot_A_seed42/corpus/facts/chinese/source.txt` | 4 | — | `fd417e41397e` | —
`results/clkt/pilot_4k/pilot_A_seed42/corpus/facts/english/source.txt` | 4 | — | `5290dc4d50f0` | —
`results/clkt/pilot_4k/pilot_A_seed42/corpus/facts/indonesian/source.txt` | 4 | — | `d3a789832075` | —
`results/clkt/pilot_4k/pilot_A_seed42/corpus/facts/japanese/source.txt` | 4 | — | `9ccd662b7103` | —
`results/clkt/pilot_4k/pilot_A_seed42/corpus/facts/korean/source.txt` | 4 | — | `698a8b4c5c65` | —
`results/clkt/pilot_4k/pilot_A_seed42/corpus/indonesian/general_filler.txt` | 200 | — | `5b94584c91aa` | —
`results/clkt/pilot_4k/pilot_A_seed42/corpus/japanese/general_filler.txt` | 200 | — | `00de230fd3e5` | —
`results/clkt/pilot_4k/pilot_A_seed42/corpus/korean/general_filler.txt` | 200 | — | `5d3dcdacf4b3` | —
`results/clkt/pilot_4k/pilot_A_seed42/corpus/mixed/arm_A_unpaired_docs.txt` | 360 | — | `820e749a9253` | —
`results/clkt/pilot_4k/pilot_A_seed42/indexes/fact_shard_ar.idx.jsonl` | 2 | — | `7de3a427057e` | 2 records
`results/clkt/pilot_4k/pilot_A_seed42/indexes/fact_shard_en.idx.jsonl` | 2 | — | `226bbaaf658d` | 2 records
`results/clkt/pilot_4k/pilot_A_seed42/indexes/fact_shard_id.idx.jsonl` | 2 | — | `4068c4c54a6d` | 2 records
`results/clkt/pilot_4k/pilot_A_seed42/indexes/fact_shard_ja.idx.jsonl` | 2 | — | `8fd972e97144` | 2 records
`results/clkt/pilot_4k/pilot_A_seed42/indexes/fact_shard_ko.idx.jsonl` | 2 | — | `05e7e689702c` | 2 records
`results/clkt/pilot_4k/pilot_A_seed42/indexes/fact_shard_zh.idx.jsonl` | 2 | — | `c69fe41f11e5` | 2 records
`results/clkt/pilot_4k/pilot_A_seed42/leakage_audit.json` | 53 | — | `888294e0858b` | JSON dict
`results/clkt/pilot_4k/pilot_A_seed42/manifest.json` | 205 | — | `279e682dd0d6` | JSON dict
`results/clkt/pilot_4k/pilot_A_seed43/corpus/arabic/general_filler.txt` | 200 | — | `14e8cd03eb4d` | —
`results/clkt/pilot_4k/pilot_A_seed43/corpus/chinese/general_filler.txt` | 200 | — | `abb9c82567ac` | —
`results/clkt/pilot_4k/pilot_A_seed43/corpus/english/general_filler.txt` | 200 | — | `2c2545022e61` | —
`results/clkt/pilot_4k/pilot_A_seed43/corpus/facts/arabic/source.txt` | 4 | — | `55a30029ef8b` | —
`results/clkt/pilot_4k/pilot_A_seed43/corpus/facts/chinese/source.txt` | 4 | — | `fd417e41397e` | —
`results/clkt/pilot_4k/pilot_A_seed43/corpus/facts/english/source.txt` | 4 | — | `5290dc4d50f0` | —
`results/clkt/pilot_4k/pilot_A_seed43/corpus/facts/indonesian/source.txt` | 4 | — | `d3a789832075` | —
`results/clkt/pilot_4k/pilot_A_seed43/corpus/facts/japanese/source.txt` | 4 | — | `9ccd662b7103` | —
`results/clkt/pilot_4k/pilot_A_seed43/corpus/facts/korean/source.txt` | 4 | — | `698a8b4c5c65` | —
`results/clkt/pilot_4k/pilot_A_seed43/corpus/indonesian/general_filler.txt` | 200 | — | `5d827de4cc60` | —
`results/clkt/pilot_4k/pilot_A_seed43/corpus/japanese/general_filler.txt` | 200 | — | `9440fd5a52b5` | —
`results/clkt/pilot_4k/pilot_A_seed43/corpus/korean/general_filler.txt` | 200 | — | `dca750deeb19` | —
`results/clkt/pilot_4k/pilot_A_seed43/corpus/mixed/arm_A_unpaired_docs.txt` | 360 | — | `820e749a9253` | —
`results/clkt/pilot_4k/pilot_A_seed43/indexes/fact_shard_ar.idx.jsonl` | 2 | — | `7de3a427057e` | 2 records
`results/clkt/pilot_4k/pilot_A_seed43/indexes/fact_shard_en.idx.jsonl` | 2 | — | `226bbaaf658d` | 2 records
`results/clkt/pilot_4k/pilot_A_seed43/indexes/fact_shard_id.idx.jsonl` | 2 | — | `4068c4c54a6d` | 2 records
`results/clkt/pilot_4k/pilot_A_seed43/indexes/fact_shard_ja.idx.jsonl` | 2 | — | `8fd972e97144` | 2 records
`results/clkt/pilot_4k/pilot_A_seed43/indexes/fact_shard_ko.idx.jsonl` | 2 | — | `05e7e689702c` | 2 records
`results/clkt/pilot_4k/pilot_A_seed43/indexes/fact_shard_zh.idx.jsonl` | 2 | — | `c69fe41f11e5` | 2 records
`results/clkt/pilot_4k/pilot_A_seed43/leakage_audit.json` | 53 | — | `ba1ac354db64` | JSON dict
`results/clkt/pilot_4k/pilot_A_seed43/manifest.json` | 205 | — | `c9f4a57c7113` | JSON dict
`results/clkt/pilot_4k/pilot_A_seed44/corpus/arabic/general_filler.txt` | 200 | — | `bffd37a40db9` | —
`results/clkt/pilot_4k/pilot_A_seed44/corpus/chinese/general_filler.txt` | 200 | — | `5a38a9d89677` | —
`results/clkt/pilot_4k/pilot_A_seed44/corpus/english/general_filler.txt` | 200 | — | `1121c204c37d` | —
`results/clkt/pilot_4k/pilot_A_seed44/corpus/facts/arabic/source.txt` | 4 | — | `55a30029ef8b` | —
`results/clkt/pilot_4k/pilot_A_seed44/corpus/facts/chinese/source.txt` | 4 | — | `fd417e41397e` | —
`results/clkt/pilot_4k/pilot_A_seed44/corpus/facts/english/source.txt` | 4 | — | `5290dc4d50f0` | —
`results/clkt/pilot_4k/pilot_A_seed44/corpus/facts/indonesian/source.txt` | 4 | — | `d3a789832075` | —
`results/clkt/pilot_4k/pilot_A_seed44/corpus/facts/japanese/source.txt` | 4 | — | `9ccd662b7103` | —
`results/clkt/pilot_4k/pilot_A_seed44/corpus/facts/korean/source.txt` | 4 | — | `698a8b4c5c65` | —
`results/clkt/pilot_4k/pilot_A_seed44/corpus/indonesian/general_filler.txt` | 200 | — | `6688916a20df` | —
`results/clkt/pilot_4k/pilot_A_seed44/corpus/japanese/general_filler.txt` | 200 | — | `67c02b116af6` | —
`results/clkt/pilot_4k/pilot_A_seed44/corpus/korean/general_filler.txt` | 200 | — | `65d894653a73` | —
`results/clkt/pilot_4k/pilot_A_seed44/corpus/mixed/arm_A_unpaired_docs.txt` | 360 | — | `820e749a9253` | —
`results/clkt/pilot_4k/pilot_A_seed44/indexes/fact_shard_ar.idx.jsonl` | 2 | — | `7de3a427057e` | 2 records
`results/clkt/pilot_4k/pilot_A_seed44/indexes/fact_shard_en.idx.jsonl` | 2 | — | `226bbaaf658d` | 2 records
`results/clkt/pilot_4k/pilot_A_seed44/indexes/fact_shard_id.idx.jsonl` | 2 | — | `4068c4c54a6d` | 2 records
`results/clkt/pilot_4k/pilot_A_seed44/indexes/fact_shard_ja.idx.jsonl` | 2 | — | `8fd972e97144` | 2 records
`results/clkt/pilot_4k/pilot_A_seed44/indexes/fact_shard_ko.idx.jsonl` | 2 | — | `05e7e689702c` | 2 records
`results/clkt/pilot_4k/pilot_A_seed44/indexes/fact_shard_zh.idx.jsonl` | 2 | — | `c69fe41f11e5` | 2 records
`results/clkt/pilot_4k/pilot_A_seed44/leakage_audit.json` | 53 | — | `dd810143f27f` | JSON dict
`results/clkt/pilot_4k/pilot_A_seed44/manifest.json` | 205 | — | `60c515ee3596` | JSON dict
`results/clkt/pilot_4k/pilot_B_seed42/corpus/arabic/general_filler.txt` | 200 | — | `42415f56e88b` | —
`results/clkt/pilot_4k/pilot_B_seed42/corpus/chinese/general_filler.txt` | 200 | — | `30c401f66eea` | —
`results/clkt/pilot_4k/pilot_B_seed42/corpus/english/general_filler.txt` | 200 | — | `4f977e72677d` | —
`results/clkt/pilot_4k/pilot_B_seed42/corpus/facts/arabic/source.txt` | 4 | — | `55a30029ef8b` | —
`results/clkt/pilot_4k/pilot_B_seed42/corpus/facts/chinese/source.txt` | 4 | — | `fd417e41397e` | —
`results/clkt/pilot_4k/pilot_B_seed42/corpus/facts/english/source.txt` | 4 | — | `5290dc4d50f0` | —
`results/clkt/pilot_4k/pilot_B_seed42/corpus/facts/indonesian/source.txt` | 4 | — | `d3a789832075` | —
`results/clkt/pilot_4k/pilot_B_seed42/corpus/facts/japanese/source.txt` | 4 | — | `9ccd662b7103` | —
`results/clkt/pilot_4k/pilot_B_seed42/corpus/facts/korean/source.txt` | 4 | — | `698a8b4c5c65` | —
`results/clkt/pilot_4k/pilot_B_seed42/corpus/indonesian/general_filler.txt` | 200 | — | `5b94584c91aa` | —
`results/clkt/pilot_4k/pilot_B_seed42/corpus/japanese/general_filler.txt` | 200 | — | `00de230fd3e5` | —
`results/clkt/pilot_4k/pilot_B_seed42/corpus/korean/general_filler.txt` | 200 | — | `5d3dcdacf4b3` | —
`results/clkt/pilot_4k/pilot_B_seed42/corpus/mixed/arm_B_pairs.txt` | 255 | — | `51329e8661c6` | —
`results/clkt/pilot_4k/pilot_B_seed42/indexes/arm_B_pairs.idx.jsonl` | 60 | — | `11990a52799c` | 60 records
`results/clkt/pilot_4k/pilot_B_seed42/indexes/fact_shard_ar.idx.jsonl` | 2 | — | `7de3a427057e` | 2 records
`results/clkt/pilot_4k/pilot_B_seed42/indexes/fact_shard_en.idx.jsonl` | 2 | — | `226bbaaf658d` | 2 records
`results/clkt/pilot_4k/pilot_B_seed42/indexes/fact_shard_id.idx.jsonl` | 2 | — | `4068c4c54a6d` | 2 records
`results/clkt/pilot_4k/pilot_B_seed42/indexes/fact_shard_ja.idx.jsonl` | 2 | — | `8fd972e97144` | 2 records
`results/clkt/pilot_4k/pilot_B_seed42/indexes/fact_shard_ko.idx.jsonl` | 2 | — | `05e7e689702c` | 2 records
`results/clkt/pilot_4k/pilot_B_seed42/indexes/fact_shard_zh.idx.jsonl` | 2 | — | `c69fe41f11e5` | 2 records
`results/clkt/pilot_4k/pilot_B_seed42/leakage_audit.json` | 53 | — | `36ef4b0200df` | JSON dict
`results/clkt/pilot_4k/pilot_B_seed42/manifest.json` | 225 | — | `af58b0af5249` | JSON dict
`results/clkt/pilot_4k/pilot_B_seed43/corpus/arabic/general_filler.txt` | 200 | — | `14e8cd03eb4d` | —
`results/clkt/pilot_4k/pilot_B_seed43/corpus/chinese/general_filler.txt` | 200 | — | `abb9c82567ac` | —
`results/clkt/pilot_4k/pilot_B_seed43/corpus/english/general_filler.txt` | 200 | — | `2c2545022e61` | —
`results/clkt/pilot_4k/pilot_B_seed43/corpus/facts/arabic/source.txt` | 4 | — | `55a30029ef8b` | —
`results/clkt/pilot_4k/pilot_B_seed43/corpus/facts/chinese/source.txt` | 4 | — | `fd417e41397e` | —
`results/clkt/pilot_4k/pilot_B_seed43/corpus/facts/english/source.txt` | 4 | — | `5290dc4d50f0` | —
`results/clkt/pilot_4k/pilot_B_seed43/corpus/facts/indonesian/source.txt` | 4 | — | `d3a789832075` | —
`results/clkt/pilot_4k/pilot_B_seed43/corpus/facts/japanese/source.txt` | 4 | — | `9ccd662b7103` | —
`results/clkt/pilot_4k/pilot_B_seed43/corpus/facts/korean/source.txt` | 4 | — | `698a8b4c5c65` | —
`results/clkt/pilot_4k/pilot_B_seed43/corpus/indonesian/general_filler.txt` | 200 | — | `5d827de4cc60` | —
`results/clkt/pilot_4k/pilot_B_seed43/corpus/japanese/general_filler.txt` | 200 | — | `9440fd5a52b5` | —
`results/clkt/pilot_4k/pilot_B_seed43/corpus/korean/general_filler.txt` | 200 | — | `dca750deeb19` | —
`results/clkt/pilot_4k/pilot_B_seed43/corpus/mixed/arm_B_pairs.txt` | 255 | — | `51329e8661c6` | —
`results/clkt/pilot_4k/pilot_B_seed43/indexes/arm_B_pairs.idx.jsonl` | 60 | — | `11990a52799c` | 60 records
`results/clkt/pilot_4k/pilot_B_seed43/indexes/fact_shard_ar.idx.jsonl` | 2 | — | `7de3a427057e` | 2 records
`results/clkt/pilot_4k/pilot_B_seed43/indexes/fact_shard_en.idx.jsonl` | 2 | — | `226bbaaf658d` | 2 records
`results/clkt/pilot_4k/pilot_B_seed43/indexes/fact_shard_id.idx.jsonl` | 2 | — | `4068c4c54a6d` | 2 records
`results/clkt/pilot_4k/pilot_B_seed43/indexes/fact_shard_ja.idx.jsonl` | 2 | — | `8fd972e97144` | 2 records
`results/clkt/pilot_4k/pilot_B_seed43/indexes/fact_shard_ko.idx.jsonl` | 2 | — | `05e7e689702c` | 2 records
`results/clkt/pilot_4k/pilot_B_seed43/indexes/fact_shard_zh.idx.jsonl` | 2 | — | `c69fe41f11e5` | 2 records
`results/clkt/pilot_4k/pilot_B_seed43/leakage_audit.json` | 53 | — | `32cc6e1709f0` | JSON dict
`results/clkt/pilot_4k/pilot_B_seed43/manifest.json` | 225 | — | `4ba8e2917533` | JSON dict
`results/clkt/pilot_4k/pilot_B_seed44/corpus/arabic/general_filler.txt` | 200 | — | `bffd37a40db9` | —
`results/clkt/pilot_4k/pilot_B_seed44/corpus/chinese/general_filler.txt` | 200 | — | `5a38a9d89677` | —
`results/clkt/pilot_4k/pilot_B_seed44/corpus/english/general_filler.txt` | 200 | — | `1121c204c37d` | —
`results/clkt/pilot_4k/pilot_B_seed44/corpus/facts/arabic/source.txt` | 4 | — | `55a30029ef8b` | —
`results/clkt/pilot_4k/pilot_B_seed44/corpus/facts/chinese/source.txt` | 4 | — | `fd417e41397e` | —
`results/clkt/pilot_4k/pilot_B_seed44/corpus/facts/english/source.txt` | 4 | — | `5290dc4d50f0` | —
`results/clkt/pilot_4k/pilot_B_seed44/corpus/facts/indonesian/source.txt` | 4 | — | `d3a789832075` | —
`results/clkt/pilot_4k/pilot_B_seed44/corpus/facts/japanese/source.txt` | 4 | — | `9ccd662b7103` | —
`results/clkt/pilot_4k/pilot_B_seed44/corpus/facts/korean/source.txt` | 4 | — | `698a8b4c5c65` | —
`results/clkt/pilot_4k/pilot_B_seed44/corpus/indonesian/general_filler.txt` | 200 | — | `6688916a20df` | —
`results/clkt/pilot_4k/pilot_B_seed44/corpus/japanese/general_filler.txt` | 200 | — | `67c02b116af6` | —
`results/clkt/pilot_4k/pilot_B_seed44/corpus/korean/general_filler.txt` | 200 | — | `65d894653a73` | —
`results/clkt/pilot_4k/pilot_B_seed44/corpus/mixed/arm_B_pairs.txt` | 255 | — | `51329e8661c6` | —
`results/clkt/pilot_4k/pilot_B_seed44/indexes/arm_B_pairs.idx.jsonl` | 60 | — | `11990a52799c` | 60 records
`results/clkt/pilot_4k/pilot_B_seed44/indexes/fact_shard_ar.idx.jsonl` | 2 | — | `7de3a427057e` | 2 records
`results/clkt/pilot_4k/pilot_B_seed44/indexes/fact_shard_en.idx.jsonl` | 2 | — | `226bbaaf658d` | 2 records
`results/clkt/pilot_4k/pilot_B_seed44/indexes/fact_shard_id.idx.jsonl` | 2 | — | `4068c4c54a6d` | 2 records
`results/clkt/pilot_4k/pilot_B_seed44/indexes/fact_shard_ja.idx.jsonl` | 2 | — | `8fd972e97144` | 2 records
`results/clkt/pilot_4k/pilot_B_seed44/indexes/fact_shard_ko.idx.jsonl` | 2 | — | `05e7e689702c` | 2 records
`results/clkt/pilot_4k/pilot_B_seed44/indexes/fact_shard_zh.idx.jsonl` | 2 | — | `c69fe41f11e5` | 2 records
`results/clkt/pilot_4k/pilot_B_seed44/leakage_audit.json` | 53 | — | `7badce29a1a7` | JSON dict
`results/clkt/pilot_4k/pilot_B_seed44/manifest.json` | 225 | — | `0b36e1f6932c` | JSON dict
`results/clkt/pilot_4k/pilot_C_seed42/corpus/arabic/general_filler.txt` | 200 | — | `42415f56e88b` | —
`results/clkt/pilot_4k/pilot_C_seed42/corpus/chinese/general_filler.txt` | 200 | — | `30c401f66eea` | —
`results/clkt/pilot_4k/pilot_C_seed42/corpus/english/general_filler.txt` | 200 | — | `4f977e72677d` | —
`results/clkt/pilot_4k/pilot_C_seed42/corpus/facts/arabic/source.txt` | 4 | — | `55a30029ef8b` | —
`results/clkt/pilot_4k/pilot_C_seed42/corpus/facts/chinese/source.txt` | 4 | — | `fd417e41397e` | —
`results/clkt/pilot_4k/pilot_C_seed42/corpus/facts/english/source.txt` | 4 | — | `5290dc4d50f0` | —
`results/clkt/pilot_4k/pilot_C_seed42/corpus/facts/indonesian/source.txt` | 4 | — | `d3a789832075` | —
`results/clkt/pilot_4k/pilot_C_seed42/corpus/facts/japanese/source.txt` | 4 | — | `9ccd662b7103` | —
`results/clkt/pilot_4k/pilot_C_seed42/corpus/facts/korean/source.txt` | 4 | — | `698a8b4c5c65` | —
`results/clkt/pilot_4k/pilot_C_seed42/corpus/indonesian/general_filler.txt` | 200 | — | `5b94584c91aa` | —
`results/clkt/pilot_4k/pilot_C_seed42/corpus/japanese/general_filler.txt` | 200 | — | `00de230fd3e5` | —
`results/clkt/pilot_4k/pilot_C_seed42/corpus/korean/general_filler.txt` | 200 | — | `5d3dcdacf4b3` | —
`results/clkt/pilot_4k/pilot_C_seed42/corpus/mixed/arm_C_pairs.txt` | 255 | — | `c2f81efaf026` | —
`results/clkt/pilot_4k/pilot_C_seed42/indexes/arm_C_pairs.idx.jsonl` | 60 | — | `ce3b4fcad252` | 60 records
`results/clkt/pilot_4k/pilot_C_seed42/indexes/fact_shard_ar.idx.jsonl` | 2 | — | `7de3a427057e` | 2 records
`results/clkt/pilot_4k/pilot_C_seed42/indexes/fact_shard_en.idx.jsonl` | 2 | — | `226bbaaf658d` | 2 records
`results/clkt/pilot_4k/pilot_C_seed42/indexes/fact_shard_id.idx.jsonl` | 2 | — | `4068c4c54a6d` | 2 records
`results/clkt/pilot_4k/pilot_C_seed42/indexes/fact_shard_ja.idx.jsonl` | 2 | — | `8fd972e97144` | 2 records
`results/clkt/pilot_4k/pilot_C_seed42/indexes/fact_shard_ko.idx.jsonl` | 2 | — | `05e7e689702c` | 2 records
`results/clkt/pilot_4k/pilot_C_seed42/indexes/fact_shard_zh.idx.jsonl` | 2 | — | `c69fe41f11e5` | 2 records
`results/clkt/pilot_4k/pilot_C_seed42/leakage_audit.json` | 53 | — | `40c6551120d0` | JSON dict
`results/clkt/pilot_4k/pilot_C_seed42/manifest.json` | 250 | — | `4f5b388a72e3` | JSON dict
`results/clkt/pilot_4k/pilot_C_seed43/corpus/arabic/general_filler.txt` | 200 | — | `14e8cd03eb4d` | —
`results/clkt/pilot_4k/pilot_C_seed43/corpus/chinese/general_filler.txt` | 200 | — | `abb9c82567ac` | —
`results/clkt/pilot_4k/pilot_C_seed43/corpus/english/general_filler.txt` | 200 | — | `2c2545022e61` | —
`results/clkt/pilot_4k/pilot_C_seed43/corpus/facts/arabic/source.txt` | 4 | — | `55a30029ef8b` | —
`results/clkt/pilot_4k/pilot_C_seed43/corpus/facts/chinese/source.txt` | 4 | — | `fd417e41397e` | —
`results/clkt/pilot_4k/pilot_C_seed43/corpus/facts/english/source.txt` | 4 | — | `5290dc4d50f0` | —
`results/clkt/pilot_4k/pilot_C_seed43/corpus/facts/indonesian/source.txt` | 4 | — | `d3a789832075` | —
`results/clkt/pilot_4k/pilot_C_seed43/corpus/facts/japanese/source.txt` | 4 | — | `9ccd662b7103` | —
`results/clkt/pilot_4k/pilot_C_seed43/corpus/facts/korean/source.txt` | 4 | — | `698a8b4c5c65` | —
`results/clkt/pilot_4k/pilot_C_seed43/corpus/indonesian/general_filler.txt` | 200 | — | `5d827de4cc60` | —
`results/clkt/pilot_4k/pilot_C_seed43/corpus/japanese/general_filler.txt` | 200 | — | `9440fd5a52b5` | —
`results/clkt/pilot_4k/pilot_C_seed43/corpus/korean/general_filler.txt` | 200 | — | `dca750deeb19` | —
`results/clkt/pilot_4k/pilot_C_seed43/corpus/mixed/arm_C_pairs.txt` | 255 | — | `8f1bb0e3d458` | —
`results/clkt/pilot_4k/pilot_C_seed43/indexes/arm_C_pairs.idx.jsonl` | 60 | — | `7e59d54c7968` | 60 records
`results/clkt/pilot_4k/pilot_C_seed43/indexes/fact_shard_ar.idx.jsonl` | 2 | — | `7de3a427057e` | 2 records
`results/clkt/pilot_4k/pilot_C_seed43/indexes/fact_shard_en.idx.jsonl` | 2 | — | `226bbaaf658d` | 2 records
`results/clkt/pilot_4k/pilot_C_seed43/indexes/fact_shard_id.idx.jsonl` | 2 | — | `4068c4c54a6d` | 2 records
`results/clkt/pilot_4k/pilot_C_seed43/indexes/fact_shard_ja.idx.jsonl` | 2 | — | `8fd972e97144` | 2 records
`results/clkt/pilot_4k/pilot_C_seed43/indexes/fact_shard_ko.idx.jsonl` | 2 | — | `05e7e689702c` | 2 records
`results/clkt/pilot_4k/pilot_C_seed43/indexes/fact_shard_zh.idx.jsonl` | 2 | — | `c69fe41f11e5` | 2 records
`results/clkt/pilot_4k/pilot_C_seed43/leakage_audit.json` | 53 | — | `054f89ad5d5e` | JSON dict
`results/clkt/pilot_4k/pilot_C_seed43/manifest.json` | 250 | — | `498106fdee7d` | JSON dict
`results/clkt/pilot_4k/pilot_C_seed44/corpus/arabic/general_filler.txt` | 200 | — | `bffd37a40db9` | —
`results/clkt/pilot_4k/pilot_C_seed44/corpus/chinese/general_filler.txt` | 200 | — | `5a38a9d89677` | —
`results/clkt/pilot_4k/pilot_C_seed44/corpus/english/general_filler.txt` | 200 | — | `1121c204c37d` | —
`results/clkt/pilot_4k/pilot_C_seed44/corpus/facts/arabic/source.txt` | 4 | — | `55a30029ef8b` | —
`results/clkt/pilot_4k/pilot_C_seed44/corpus/facts/chinese/source.txt` | 4 | — | `fd417e41397e` | —
`results/clkt/pilot_4k/pilot_C_seed44/corpus/facts/english/source.txt` | 4 | — | `5290dc4d50f0` | —
`results/clkt/pilot_4k/pilot_C_seed44/corpus/facts/indonesian/source.txt` | 4 | — | `d3a789832075` | —
`results/clkt/pilot_4k/pilot_C_seed44/corpus/facts/japanese/source.txt` | 4 | — | `9ccd662b7103` | —
`results/clkt/pilot_4k/pilot_C_seed44/corpus/facts/korean/source.txt` | 4 | — | `698a8b4c5c65` | —
`results/clkt/pilot_4k/pilot_C_seed44/corpus/indonesian/general_filler.txt` | 200 | — | `6688916a20df` | —
`results/clkt/pilot_4k/pilot_C_seed44/corpus/japanese/general_filler.txt` | 200 | — | `67c02b116af6` | —
`results/clkt/pilot_4k/pilot_C_seed44/corpus/korean/general_filler.txt` | 200 | — | `65d894653a73` | —
`results/clkt/pilot_4k/pilot_C_seed44/corpus/mixed/arm_C_pairs.txt` | 255 | — | `3f55bd766689` | —
`results/clkt/pilot_4k/pilot_C_seed44/indexes/arm_C_pairs.idx.jsonl` | 60 | — | `a85820d6d0f0` | 60 records
`results/clkt/pilot_4k/pilot_C_seed44/indexes/fact_shard_ar.idx.jsonl` | 2 | — | `7de3a427057e` | 2 records
`results/clkt/pilot_4k/pilot_C_seed44/indexes/fact_shard_en.idx.jsonl` | 2 | — | `226bbaaf658d` | 2 records
`results/clkt/pilot_4k/pilot_C_seed44/indexes/fact_shard_id.idx.jsonl` | 2 | — | `4068c4c54a6d` | 2 records
`results/clkt/pilot_4k/pilot_C_seed44/indexes/fact_shard_ja.idx.jsonl` | 2 | — | `8fd972e97144` | 2 records
`results/clkt/pilot_4k/pilot_C_seed44/indexes/fact_shard_ko.idx.jsonl` | 2 | — | `05e7e689702c` | 2 records
`results/clkt/pilot_4k/pilot_C_seed44/indexes/fact_shard_zh.idx.jsonl` | 2 | — | `c69fe41f11e5` | 2 records
`results/clkt/pilot_4k/pilot_C_seed44/leakage_audit.json` | 53 | — | `16c196efee1d` | JSON dict
`results/clkt/pilot_4k/pilot_C_seed44/manifest.json` | 250 | — | `dabfe8fe9838` | JSON dict
`results/clkt/pilot_4k/pilot_D_seed42/corpus/arabic/general_filler.txt` | 200 | — | `42415f56e88b` | —
`results/clkt/pilot_4k/pilot_D_seed42/corpus/chinese/general_filler.txt` | 200 | — | `30c401f66eea` | —
`results/clkt/pilot_4k/pilot_D_seed42/corpus/english/general_filler.txt` | 200 | — | `4f977e72677d` | —
`results/clkt/pilot_4k/pilot_D_seed42/corpus/facts/arabic/source.txt` | 4 | — | `55a30029ef8b` | —
`results/clkt/pilot_4k/pilot_D_seed42/corpus/facts/chinese/source.txt` | 4 | — | `fd417e41397e` | —
`results/clkt/pilot_4k/pilot_D_seed42/corpus/facts/english/source.txt` | 4 | — | `5290dc4d50f0` | —
`results/clkt/pilot_4k/pilot_D_seed42/corpus/facts/indonesian/source.txt` | 4 | — | `d3a789832075` | —
`results/clkt/pilot_4k/pilot_D_seed42/corpus/facts/japanese/source.txt` | 4 | — | `9ccd662b7103` | —
`results/clkt/pilot_4k/pilot_D_seed42/corpus/facts/korean/source.txt` | 4 | — | `698a8b4c5c65` | —
`results/clkt/pilot_4k/pilot_D_seed42/corpus/indonesian/general_filler.txt` | 200 | — | `5b94584c91aa` | —
`results/clkt/pilot_4k/pilot_D_seed42/corpus/japanese/general_filler.txt` | 200 | — | `00de230fd3e5` | —
`results/clkt/pilot_4k/pilot_D_seed42/corpus/korean/general_filler.txt` | 200 | — | `5d3dcdacf4b3` | —
`results/clkt/pilot_4k/pilot_D_seed42/corpus/mixed/arm_D_pairs.txt` | 255 | — | `c2f81efaf026` | —
`results/clkt/pilot_4k/pilot_D_seed42/indexes/arm_D_pairs.idx.jsonl` | 60 | — | `da301025d15e` | 60 records
`results/clkt/pilot_4k/pilot_D_seed42/indexes/fact_shard_ar.idx.jsonl` | 2 | — | `7de3a427057e` | 2 records
`results/clkt/pilot_4k/pilot_D_seed42/indexes/fact_shard_en.idx.jsonl` | 2 | — | `226bbaaf658d` | 2 records
`results/clkt/pilot_4k/pilot_D_seed42/indexes/fact_shard_id.idx.jsonl` | 2 | — | `4068c4c54a6d` | 2 records
`results/clkt/pilot_4k/pilot_D_seed42/indexes/fact_shard_ja.idx.jsonl` | 2 | — | `8fd972e97144` | 2 records
`results/clkt/pilot_4k/pilot_D_seed42/indexes/fact_shard_ko.idx.jsonl` | 2 | — | `05e7e689702c` | 2 records
`results/clkt/pilot_4k/pilot_D_seed42/indexes/fact_shard_zh.idx.jsonl` | 2 | — | `c69fe41f11e5` | 2 records
`results/clkt/pilot_4k/pilot_D_seed42/leakage_audit.json` | 53 | — | `d47ab3d8714b` | JSON dict
`results/clkt/pilot_4k/pilot_D_seed42/manifest.json` | 250 | — | `c68dc3ecf60b` | JSON dict
`results/clkt/pilot_4k/pilot_D_seed43/corpus/arabic/general_filler.txt` | 200 | — | `14e8cd03eb4d` | —
`results/clkt/pilot_4k/pilot_D_seed43/corpus/chinese/general_filler.txt` | 200 | — | `abb9c82567ac` | —
`results/clkt/pilot_4k/pilot_D_seed43/corpus/english/general_filler.txt` | 200 | — | `2c2545022e61` | —
`results/clkt/pilot_4k/pilot_D_seed43/corpus/facts/arabic/source.txt` | 4 | — | `55a30029ef8b` | —
`results/clkt/pilot_4k/pilot_D_seed43/corpus/facts/chinese/source.txt` | 4 | — | `fd417e41397e` | —
`results/clkt/pilot_4k/pilot_D_seed43/corpus/facts/english/source.txt` | 4 | — | `5290dc4d50f0` | —
`results/clkt/pilot_4k/pilot_D_seed43/corpus/facts/indonesian/source.txt` | 4 | — | `d3a789832075` | —
`results/clkt/pilot_4k/pilot_D_seed43/corpus/facts/japanese/source.txt` | 4 | — | `9ccd662b7103` | —
`results/clkt/pilot_4k/pilot_D_seed43/corpus/facts/korean/source.txt` | 4 | — | `698a8b4c5c65` | —
`results/clkt/pilot_4k/pilot_D_seed43/corpus/indonesian/general_filler.txt` | 200 | — | `5d827de4cc60` | —
`results/clkt/pilot_4k/pilot_D_seed43/corpus/japanese/general_filler.txt` | 200 | — | `9440fd5a52b5` | —
`results/clkt/pilot_4k/pilot_D_seed43/corpus/korean/general_filler.txt` | 200 | — | `dca750deeb19` | —
`results/clkt/pilot_4k/pilot_D_seed43/corpus/mixed/arm_D_pairs.txt` | 255 | — | `8f1bb0e3d458` | —
`results/clkt/pilot_4k/pilot_D_seed43/indexes/arm_D_pairs.idx.jsonl` | 60 | — | `c3b8269db418` | 60 records
`results/clkt/pilot_4k/pilot_D_seed43/indexes/fact_shard_ar.idx.jsonl` | 2 | — | `7de3a427057e` | 2 records
`results/clkt/pilot_4k/pilot_D_seed43/indexes/fact_shard_en.idx.jsonl` | 2 | — | `226bbaaf658d` | 2 records
`results/clkt/pilot_4k/pilot_D_seed43/indexes/fact_shard_id.idx.jsonl` | 2 | — | `4068c4c54a6d` | 2 records
`results/clkt/pilot_4k/pilot_D_seed43/indexes/fact_shard_ja.idx.jsonl` | 2 | — | `8fd972e97144` | 2 records
`results/clkt/pilot_4k/pilot_D_seed43/indexes/fact_shard_ko.idx.jsonl` | 2 | — | `05e7e689702c` | 2 records
`results/clkt/pilot_4k/pilot_D_seed43/indexes/fact_shard_zh.idx.jsonl` | 2 | — | `c69fe41f11e5` | 2 records
`results/clkt/pilot_4k/pilot_D_seed43/leakage_audit.json` | 53 | — | `8c039ab70967` | JSON dict
`results/clkt/pilot_4k/pilot_D_seed43/manifest.json` | 250 | — | `cd920d19e42b` | JSON dict
`results/clkt/pilot_4k/pilot_D_seed44/corpus/arabic/general_filler.txt` | 200 | — | `bffd37a40db9` | —
`results/clkt/pilot_4k/pilot_D_seed44/corpus/chinese/general_filler.txt` | 200 | — | `5a38a9d89677` | —
`results/clkt/pilot_4k/pilot_D_seed44/corpus/english/general_filler.txt` | 200 | — | `1121c204c37d` | —
`results/clkt/pilot_4k/pilot_D_seed44/corpus/facts/arabic/source.txt` | 4 | — | `55a30029ef8b` | —
`results/clkt/pilot_4k/pilot_D_seed44/corpus/facts/chinese/source.txt` | 4 | — | `fd417e41397e` | —
`results/clkt/pilot_4k/pilot_D_seed44/corpus/facts/english/source.txt` | 4 | — | `5290dc4d50f0` | —
`results/clkt/pilot_4k/pilot_D_seed44/corpus/facts/indonesian/source.txt` | 4 | — | `d3a789832075` | —
`results/clkt/pilot_4k/pilot_D_seed44/corpus/facts/japanese/source.txt` | 4 | — | `9ccd662b7103` | —
`results/clkt/pilot_4k/pilot_D_seed44/corpus/facts/korean/source.txt` | 4 | — | `698a8b4c5c65` | —
`results/clkt/pilot_4k/pilot_D_seed44/corpus/indonesian/general_filler.txt` | 200 | — | `6688916a20df` | —
`results/clkt/pilot_4k/pilot_D_seed44/corpus/japanese/general_filler.txt` | 200 | — | `67c02b116af6` | —
`results/clkt/pilot_4k/pilot_D_seed44/corpus/korean/general_filler.txt` | 200 | — | `65d894653a73` | —
`results/clkt/pilot_4k/pilot_D_seed44/corpus/mixed/arm_D_pairs.txt` | 255 | — | `3f55bd766689` | —
`results/clkt/pilot_4k/pilot_D_seed44/indexes/arm_D_pairs.idx.jsonl` | 60 | — | `8f8f2d88e5a9` | 60 records
`results/clkt/pilot_4k/pilot_D_seed44/indexes/fact_shard_ar.idx.jsonl` | 2 | — | `7de3a427057e` | 2 records
`results/clkt/pilot_4k/pilot_D_seed44/indexes/fact_shard_en.idx.jsonl` | 2 | — | `226bbaaf658d` | 2 records
`results/clkt/pilot_4k/pilot_D_seed44/indexes/fact_shard_id.idx.jsonl` | 2 | — | `4068c4c54a6d` | 2 records
`results/clkt/pilot_4k/pilot_D_seed44/indexes/fact_shard_ja.idx.jsonl` | 2 | — | `8fd972e97144` | 2 records
`results/clkt/pilot_4k/pilot_D_seed44/indexes/fact_shard_ko.idx.jsonl` | 2 | — | `05e7e689702c` | 2 records
`results/clkt/pilot_4k/pilot_D_seed44/indexes/fact_shard_zh.idx.jsonl` | 2 | — | `c69fe41f11e5` | 2 records
`results/clkt/pilot_4k/pilot_D_seed44/leakage_audit.json` | 53 | — | `53538f7de712` | JSON dict
`results/clkt/pilot_4k/pilot_D_seed44/manifest.json` | 250 | — | `aecc4471d09d` | JSON dict
`results/clkt/pilot_4k/pilot_suite.json` | 1994 | — | `105806b35bf2` | JSON dict
`results/clkt/plan_180b_10pct.json` | 219 | — | `e58445c39a7b` | JSON dict
`results/clkt/plan_220b_10pct.json` | 219 | — | `000d2944fd07` | JSON dict
`results/demo_eval_base_sft.json` | 333 | — | `8c9ab570a948` | JSON dict
`results/demo_eval_fact_complete.json` | 333 | — | `55ee933bc488` | JSON dict
`results/demo_eval_facts_ckpt.json` | 333 | — | `27dbf474492c` | JSON dict
`results/facts_eval.json` | 908 | — | `85752166a276` | JSON dict
`results/facts_eval_v8_buggy_backup.json` | 421 | — | `717d3120b423` | JSON dict
`results/facts_eval_v8_honest.json` | 440 | — | `a8e9d7e0661c` | JSON dict
`results/gguf_f16.json` | 334 | — | `f8a2847bfb94` | JSON dict
`results/q_Q4_0.json` | 334 | — | `37f84aba211c` | JSON dict
`results/q_Q4_K_M.json` | 334 | — | `fec836c5bb88` | JSON dict
`results/q_Q5_K_M.json` | 334 | — | `46d765c36674` | JSON dict
`results/q_Q8_0.json` | 334 | — | `f233247de297` | JSON dict
`results/q_f16.json` | 334 | — | `3dce92d1ac7e` | JSON dict
`results/translation_eval.json` | 156 | — | `7efc43f0117e` | JSON dict
`results/translation_eval_baseline.json` | 156 | — | `35274eaf036b` | JSON dict
`results/translation_eval_final.json` | 156 | — | `e789b288102a` | JSON dict
`results/translation_eval_fixed.json` | 156 | — | `b6923e17b462` | JSON dict
`results/translation_eval_new.json` | 156 | — | `88055d9edba8` | JSON dict
`results/translation_eval_updated.json` | 156 | — | `9608903adce5` | JSON dict

## sample_data_10mb

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`sample_data_10mb/arabic/ar_general.txt` | 2270 | — | `4b3a34e048fd` | —
`sample_data_10mb/chinese/zh_general.txt` | 7419 | — | `00c74f85bb25` | —
`sample_data_10mb/code/code_multi.txt` | 11373 | — | `282ff5216263` | —
`sample_data_10mb/english/en_general_stem.txt` | 8764 | — | `85ea52e30e5e` | —
`sample_data_10mb/indonesian/id_general.txt` | 10480 | — | `89c18b468dc1` | —
`sample_data_10mb/japanese/ja_general.txt` | 6901 | — | `df6778266b41` | —
`sample_data_10mb/korean/ko_general.txt` | 12203 | — | `89ab1e2726a4` | —
`sample_data_10mb/math/math_reasoning.txt` | 10455 | — | `1af5c09ee392` | —
`sample_data_10mb/mixed/parallel_6lang.txt` | 4477 | — | `7b9906d6dc04` | —

## scripts

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`scripts/FACTS_PIPELINE.md` | 102 | — | `294cb3d0a7fb` | —
`scripts/PARALLEL_ENJA_PIPELINE.md` | 96 | — | `b03f0801fe65` | —
`scripts/agent_compaction/__init__.py` | 37 | 375 | `3ddfaf4af5d4` | —
`scripts/agent_compaction/ast_outline.py` | 627 | 7338 | `23853b92b61e` | 21:SymbolSpan, 31:_norm_lang, 42:_compute_brace_depths, 135:_find_block_end, 150:_extract_python_symbols, 210:_safe_unparse, 218:_format_py_func, 232:_extract_python_regex_fallback, 265:_extract_go_symbols, 351:_extract_ts_symbols, 476:extract_symbols, 486:outline_file, 550:read_window
`scripts/agent_compaction/obs_compactor.py` | 198 | 2571 | `81fb36c3a93f` | 15:_strip_ansi, 19:compact_search, 83:compact_test_error, 127:_extract_ts_errors, 154:_extract_go_errors, 171:_extract_py_errors, 193:compact_edit_result
`scripts/agent_compaction/run_agent_cli.py` | 114 | 1619 | `aca75f604c01` | 34:make_infer_model_fn, 50:make_shell_test_runner, 66:main
`scripts/agent_compaction/runner.py` | 328 | 4206 | `8d6ceca318a0` | 42:StepTrace, 51:RunResult, 60:collect_changed_files, 104:format_final_report, 137:CompactedRepoHarness
`scripts/agent_compaction/state_renderer.py` | 247 | 3547 | `053f3d4b184b` | 40:get_token_counter, 87:WorkingState, 125:extract_requirements, 150:_trim_chars, 158:render_step_prompt, 228:parse_tool_call
`scripts/agent_compaction/test_compaction.py` | 380 | 6305 | `f4cd62fed68f` | 28:make_long_ts_file, 60:make_long_tsx_file, 94:make_long_go_file, 132:make_long_python_file, 158:TestCompactionEngine
`scripts/analyze_quant.py` | 190 | 3108 | `d6f62e8c04d6` | 27:load_st, 48:quant_rt, 79:rel_rms, 85:tensor_class, 94:_resolve, 99:main
`scripts/apply_midtrain_addons.sh` | 72 | 1159 | `39ee5cbc2bdc` | —
`scripts/ask.py` | 142 | 2170 | `dbbb20ddb96f` | 53:_resolve, 58:main
`scripts/audit_assembly.py` | 105 | 1630 | `1d6958e76b8e` | 35:main
`scripts/audit_corpus.py` | 195 | 2599 | `c988f07cd2aa` | 42:detect_lang, 59:sample_lines, 83:main
`scripts/audit_crosslingual_leakage.py` | 734 | 10954 | `742433d13fd7` | 43:compute_corpus_hash, 63:_portable_rel, 74:_is_windows_drive_path, 78:verify_audit_report_freshness, 216:_kanji_to_int_str, 234:normalize_for_audit, 250:allowed, 274:audit_structured, 302:_iter_corpus_docs, 360:_extract_ngrams, 368:_contains_term, 378:scan_free_text, 531:verify_exposures, 588:_load_jsonl, 597:run_full_audit, 695:main
`scripts/audit_data.py` | 100 | 1681 | `b18300bf23bf` | —
`scripts/audit_facts_dataset.py` | 238 | 3479 | `384fe091c9f6` | 57:has_ja, 61:has_lat, 65:parse_text, 74:is_generic, 82:pct, 86:normalize_subject, 92:main
`scripts/audit_facts_tier1.py` | 126 | 1960 | `24aae61d9768` | 32:main
`scripts/audit_injection.py` | 97 | 1220 | `407484cb4e0c` | 35:main
`scripts/audit_registry_estimates.py` | 309 | 4481 | `fa3036c48ecb` | 74:load_json, 81:fetch, 94:measure_rfc, 105:measure_pdf, 125:measure_wiki, 142:build_units, 161:unit_count, 174:derive, 205:selftest, 244:main
`scripts/audit_sft.py` | 170 | 1928 | `519387e2b137` | 36:has_ja, 40:has_kana, 45:has_latin, 49:split_turn, 66:audit_row, 113:audit_file, 140:main
`scripts/audit_strict.py` | 69 | 1113 | `1548b6a73a3c` | —
`scripts/audit_v4_exhaustive.py` | 864 | 13265 | `d7eb6318ffae` | 71:FastMinHash64, 114:is_raw_code_file, 122:has_fast_repeat_loop, 129:check_code_syntax_linear, 272:iter_docs_safe, 290:check_token_layer, 335:check_doc_v4_layers, 518:classify_domain, 535:run_prepared_audit, 706:run_26_branches_audit, 839:main
`scripts/bpe_reference.py` | 315 | 4128 | `f6bc0baf1010` | 33:bytes_to_unicode, 56:BPEReference, 244:main
`scripts/build_128k_longctx_corpus.py` | 503 | 8132 | `af9c6478fcb0` | 56:load_decoder, 66:has_japanese, 70:has_hangul, 74:has_han, 78:has_arabic, 82:is_clean, 86:is_clean_ar, 92:is_clean_zh, 96:is_clean_ja, 100:is_clean_ko, 104:is_clean_latin, 112:iter_long_docs_from_zst, 159:pack_stream_to_128k, 237:pack_fresh_text_files_to_128k, 337:pick_shards, 342:main
`scripts/build_clkt_proof_from_local_d.py` | 479 | 7165 | `e747323c0c34` | 54:_detect_lang, 73:extract_local_prose, 119:load_local_30dir_pairs, 241:materialize_arm, 397:pack_dedup_tarball, 414:main
`scripts/build_clkt_v2_from_local_d.py` | 828 | 13799 | `db100193992f` | 346:_detect_lang, 365:extract_local_prose, 410:load_local_30dir_pairs_v2, 540:materialize_arm_v2, 715:pack_dedup_tarball, 730:main
`scripts/build_code_aux_dataset.py` | 290 | 4295 | `66ba54ad88ee` | 44:t_stats, 59:t_norm, 74:t_filter, 87:t_lookup, 102:t_digits, 118:run_snippet, 128:call_fn, 134:mutate, 193:main
`scripts/build_code_instruct_sft.py` | 173 | 2175 | `d0a551a7081d` | 46:norm_ngrams, 51:load_heldout, 92:main
`scripts/build_coding_expanded.py` | 232 | 3142 | `4316203a3206` | 50:fetch, 60:chat, 64:mbpp_prompt, 72:verify, 83:build_mbpp, 115:build_humaneval, 146:to_sft, 157:to_rl, 167:write, 175:main
`scripts/build_corpus6_defensive.py` | 875 | 12359 | `22801ce66554` | 67:sha, 71:dump, 75:write, 79:clean, 83:norm, 87:require, 92:links, 96:match, 106:plan, 128:fetch, 185:note, 189:textfile, 193:getjson, 197:err, 202:member, 206:preserve, 229:index, 238:six, 280:find, 289:merge, 295:emit, 316:lookup, 321:counts, 329:asvs, 359:kev, 375:masvs, 381:top10, 387:cwe, 400:scalar, 405:rules, 435:attack, 465:ghsa, 495:stream_array, 525:nvd, 550:summarize_flows, 577:ctu, 590:uwf, 617:ember, 656:export, 735:main
`scripts/build_corpus_balance_25b.py` | 718 | 13871 | `eda842023c04` | 106:classify_subdom, 114:fast_v4_clean, 154:StagingExporter, 211:iter_wikisource_books, 261:iter_monolingual_parquet, 313:iter_parallel_multitier_parquet, 406:run_branch, 581:main
`scripts/build_corpus_v9_50b.py` | 733 | 10360 | `1c79310dcac9` | 76:hash64_bytes, 81:hash64_str, 85:build_holdout_regex, 117:index_existing_bucket_hashes_fast, 143:pair_ok, 166:clean_doc, 173:ShardWriter, 244:download_temp_file, 267:iter_prefetched_parquet, 301:stream_json_array_objects, 335:run_bucket, 649:dir_bytes, 655:main
`scripts/build_crossicpt_mini_exp.py` | 618 | 10222 | `1cbd0bc8006f` | 83:_strip_translate_and_clean, 89:_parse_multilang_comparable_file, 123:load_comparable_human_corpus, 192:build_balanced_30dir_crossicpt_records, 339:materialize_crossicpt_arm, 495:pack_crossic_tarball, 518:main
`scripts/build_crosslingual_bridges_6lang.py` | 418 | 6202 | `343899d7601e` | 67:is_denied_suite_or_title, 72:_append_staging_record, 91:http_get_json, 97:build_mdn_parallel, 188:fetch_wiki_extract, 206:build_wiki_qid_bridges, 257:build_wikidata_anchors, 380:main
`scripts/build_crosslingual_holdout.py` | 894 | 15789 | `5c05df722997` | 56:load_jsonl_facts, 84:group_facts, 95:_portable_rel, 144:generate_controlled_facts, 486:write_entity_alias_bridge, 600:generate_general_filler_corpus, 631:assign_source, 706:write_splits, 831:main
`scripts/build_crosslingual_qa.py` | 235 | 2937 | `ed72443f097e` | 43:render_qa, 67:count_assistant_mask_tokens, 82:build_qa_sft, 183:_load_ids, 197:main
`scripts/build_css_ts_ecosystem_v7.py` | 1319 | 28561 | `584b740cd5da` | 69:make_sft_row, 105:make_dpo_row, 144:make_rl_row, 179:harvest_oss_web_assets, 302:build_paired_tsx_css_case, 449:build_companion_ts_case, 555:main
`scripts/build_cuda.sh` | 104 | 1764 | `00c55f59e586` | —
`scripts/build_deploy_bundles.py` | 303 | 5715 | `cfa760c08dd1` | 47:apfs_clone, 68:patch_bundle_deploy_sh, 118:patch_bundle_env, 153:write_bundle_readme, 211:populate_common_base, 244:build_mode_b_phase1_512_slice, 268:main
`scripts/build_dpo_ceiling.py` | 328 | 4703 | `0ec8a4f649dd` | 31:turn_split, 36:length_parity_ok, 46:build_fact_attr_dpo, 84:build_translation_dpo, 165:build_math_dpo, 212:build_coding_dpo, 279:main
`scripts/build_dpo_tri.py` | 148 | 1837 | `174a3eef7d7d` | 42:has_ja, 46:direction_ok, 53:main
`scripts/build_eval_6lang_suites.py` | 1806 | 44652 | `e4688ee3567c` | 26:_wrap_instruct, 1155:build_reasoning_items, 1737:main
`scripts/build_fact_injection_corpus.py` | 676 | 11481 | `aa307be883c1` | 407:load_aliases, 425:load_facts, 466:strip_unit, 486:render, 508:load_clkt_manifest, 535:main
`scripts/build_facts_dataset.py` | 1948 | 28167 | `6fa4b09f39c2` | 958:render_fact_templates, 1027:has_ja, 1032:has_lat, 1036:clean_question, 1043:has_qid, 1047:clean_numeric_value, 1058:load_fact_overrides, 1077:override_entry_matches, 1106:apply_fact_overrides, 1142:invalid_strict_fact, 1161:render_strict_fact, 1215:render_fact_variant, 1303:write_jsonl, 1310:load_strict_facts, 1385:build_strict_dataset, 1443:weighted_choice, 1454:subject_fact_index, 1462:distractor_phrase, 1485:make_contrast_question, 1514:variant_shares, 1590:build_oversampled_dataset, 1748:main
`scripts/build_facts_dataset_v11.py` | 482 | 7353 | `a7b8e929f53e` | 227:variant_shares_v11, 262:load_alias_map, 276:normalize_new_cat_values, 290:invalid_fact_v11, 304:load_strict_facts_v11, 450:main
`scripts/build_facts_expanded.py` | 425 | 7832 | `853196806c31` | 281:load_holdout_blocklist, 299:render_fact, 335:main
`scripts/build_facts_holdout.py` | 201 | 2765 | `8757942cd8c4` | 47:parse_tsv, 65:tsv_line, 70:split_question, 78:render_eval, 91:eval_row, 109:main
`scripts/build_facts_ja.py` | 300 | 7209 | `23f127851aa1` | 270:main
`scripts/build_gsm8k_pot_sft.py` | 152 | 1788 | `4b8f5580600e` | 26:fmt_num, 38:to_number, 47:build_program, 79:main
`scripts/build_honorific_universal_v6.py` | 2084 | 47987 | `298ced24584a` | 77:load_protected_sets, 326:format_wild_prompt, 338:clean_pair_ok, 374:clean_multidomain_pair_ok, 394:_classify_into_pools, 442:mine_parallel_pools, 587:generate_matrix_scenarios, 895:load_safe_wikidata_facts, 1027:load_gsm8k_train_clean, 1057:make_sft_row, 1092:make_dpo_row, 1132:make_rl_row, 1182:main
`scripts/build_math_dataset.py` | 403 | 6844 | `efa7c5c8fb37` | 43:fmt_num, 49:plain, 60:t_arith_chain, 99:t_word_multistep, 119:t_percent_price, 137:t_ratio_share, 159:t_second_max, 179:t_sort_asc, 207:t_unit_convert, 224:t_remainder, 241:t_average, 262:t_missing_operand, 284:render, 295:main
`scripts/build_math_dataset_v2.py` | 412 | 8198 | `f25f6b45a691` | 38:fmt, 47:plain, 56:distract, 67:s_speed, 86:s_work_rate, 118:s_age, 137:s_money_chain, 159:s_pct_chain, 179:s_rect_fence, 198:s_tank, 217:s_discount_tax, 238:s_avg_replace, 261:s_arith_seq, 280:s_mixture, 302:s_clock, 343:render, 348:main
`scripts/build_math_pot.py` | 257 | 4023 | `2925500670f4` | 49:plain, 58:p_speed, 69:p_money, 84:p_discount, 99:p_tank, 111:p_avg, 127:p_series, 142:p_fence, 155:p_pct, 173:run_code_capture, 184:main
`scripts/build_mixed_bucket.py` | 155 | 2046 | `067079f757fa` | 60:load_pairs, 96:main
`scripts/build_mixed_sft.py` | 338 | 4700 | `5668e1daaadf` | 66:est_masked_tokens, 77:lang_bucket, 87:row_priority_tier, 108:scan_dir, 162:collect_pool, 180:take_token_quota, 211:parse_ratio, 227:main
`scripts/build_opsi1_103b_13domains.py` | 786 | 17311 | `9f2521607142` | 130:is_cybersec_doc, 168:classify_13dom, 190:strict_script_ok, 234:fast_v4_clean, 272:Staging13DExporter, 333:list_hf_subdir_cached, 370:iter_parquet_docs, 408:iter_jsonl_gz_books, 438:build_wave_specs, 534:run_branch, 699:main
`scripts/build_opsi1_v35_5dom_patch.py` | 848 | 15910 | `24e6ee32aa53` | 112:is_math_doc, 126:is_code_doc, 135:is_stem_med_law_doc, 146:classify_wave8_dom, 163:iter_stackv2_multifile_repos, 236:iter_wikisource_volumes, 293:iter_opus_ar_zh, 330:iter_filtered_docs, 402:build_v35_specs, 498:_save_state, 502:run_single_writer_sources, 616:run_single_pass_non_en_math_code, 757:main
`scripts/build_phase_context_corpora_6lang.py` | 1369 | 25784 | `7b117ab7ae5b` | 299:http_get_json, 311:rm_tree_force, 323:clean_v4_doc, 359:est_tok98, 364:tier_of, 376:fetch_wiki_extracts_batch, 403:resolve_qid_langlinks, 443:crawl_wiki_category_titles, 460:crawl_wikibooks_prefix, 479:build_progit_6lang_clean, 553:restore_repos_topo_multitier, 643:extract_targeted_zst_long_docs, 775:pack_pool_to_tier, 822:build_parallel_volume_from_aligned, 907:main
`scripts/build_posttrain_v9_50b.py` | 1226 | 18901 | `ab9da4ede55c` | 58:norm_key, 62:hash64, 66:FastHoldoutChecker, 79:load_holdouts, 120:bpe_len_ok, 128:stream_json_array, 162:convert_omi_solution_to_think, 187:harvest_openmath_competition, 345:harvest_oasst_multiturn, 437:build_doc_translation_and_dpo, 577:_Timeout, 581:_alarm_handler, 601:make_subtle_code_bug, 630:fetch_vezora_magicoder_raw, 670:harvest_code_sft_dpo_rl, 964:main
`scripts/build_pretrain_corpus.py` | 1232 | 18152 | `c2ab6d28cdaa` | 245:repair_newlines, 356:Bloom, 383:dedup_key, 458:_any_anchor, 469:word_repetition, 477:char_ngram_repetition, 509:_shared_reject, 525:_adult_gamble, 545:_spam_hits, 551:reject_en, 581:reject_ja, 645:reject_code, 673:reject_math, 684:reject_mixed, 703:math_score, 723:mean_line_bytes, 738:iter_docs_per_line, 746:iter_docs_paragraph, 775:iter_docs_code_lines, 809:iter_docs_math_jsonl, 836:iter_docs_math_sft, 863:file_has_separator, 875:iter_docs_separated, 898:make_reader, 921:ShardWriter, 955:resolve, 962:build, 1210:main
`scripts/build_pretrain_css_web_shard.py` | 343 | 5480 | `9f20774420cb` | 42:eval_repo, 46:load_blocked_eval_repos, 68:clean_code_doc, 83:extract_git_repo_files, 121:extract_tarball_files, 153:harvest_repo_docs, 221:main
`scripts/build_rl_ceiling.py` | 319 | 4491 | `b30460210337` | 28:norm_key, 32:load_code_holdout_sigs, 55:_Timeout, 59:_alarm_handler, 81:synthesize_phi_assert_tasks, 207:main
`scripts/build_sft_coding_dataset.py` | 499 | 10101 | `53bf1ffb299e` | 39:_read_n, 45:gen_two, 50:gen_three, 55:gen_cmp, 62:gen_abs, 67:gen_list_sum, 72:gen_list_prod, 77:gen_count_even, 82:gen_count_odd, 87:gen_count_pos, 93:gen_max, 98:gen_min, 103:gen_sum_evens, 108:gen_count_div3, 370:run_solution, 389:main
`scripts/build_sft_coding_v2.py` | 809 | 13787 | `ea04a5a4bdb1` | 46:gen_reverse_string, 51:gen_palindrome, 62:gen_count_vowels, 67:gen_second_max, 73:gen_remove_dup_sorted, 80:gen_fizzbuzz, 95:gen_primes_to_n, 102:gen_gcd, 107:gen_lcm, 112:gen_leap_year, 118:gen_grade, 124:gen_word_count, 131:gen_title_case, 138:gen_sum_digits, 143:gen_bin_to_dec, 148:gen_sort_three, 154:gen_count_char, 160:gen_swap_case, 684:esc, 695:embed_example, 699:main
`scripts/build_sft_coding_v3.py` | 429 | 7595 | `b551f9de3e76` | 29:g_mult_table_row, 34:g_diag_sum, 41:g_word_freq, 49:g_csv_parse, 56:g_rotate, 64:g_transpose, 72:g_set_inter, 80:g_second_small, 86:g_cumsum, 95:g_vowel_replace, 100:g_anagram, 115:g_power, 121:g_char_freq_dict, 128:g_median, 137:g_longer_than, 311:esc, 322:main
`scripts/build_sft_translation.py` | 176 | 2230 | `a1a14a37f1ba` | 59:has_ja, 64:word_count, 68:good_for_model, 83:render, 97:main
`scripts/build_thinking_sft.py` | 343 | 4344 | `beb11b14b8b3` | 41:fmt_val, 55:unfence, 60:ensure_python_fence, 67:turn_parts, 80:describe_code, 107:trace_for_code, 115:trace_for_assert, 125:annotate_pot_code, 188:split_math_pot, 202:split_math_v2, 216:main
`scripts/build_translation_bank.py` | 210 | 2760 | `142e2f6732ae` | 54:natural_utterance, 65:load_pair_sources, 82:main
`scripts/build_translation_curated.py` | 379 | 5907 | `f89242775a40` | 101:clean_str, 109:pair_quality_ok, 138:mine_tsv, 164:mine_long_formal, 208:build_question_translation_pairs, 234:render_pair_direction, 289:main
`scripts/build_translation_enja.py` | 153 | 1969 | `d34d126e9c63` | 37:is_en, 41:is_ja, 45:clean, 50:acceptable, 74:main
`scripts/build_translation_sft_tri.py` | 184 | 2490 | `99cb212f7cb0` | 52:bucket_of, 61:sig, 68:main
`scripts/check_arch.py` | 151 | 2773 | `4f8cf6c9da97` | 27:param_count, 45:validate, 63:report, 139:main
`scripts/check_parity.py` | 147 | 1942 | `060dd90d8908` | 36:collect_prompts, 77:run, 87:main
`scripts/clean_code_corpus.py` | 118 | 1309 | `34aff31f716c` | 34:line_ok, 47:main
`scripts/clean_corpus.py` | 506 | 6511 | `81d6df3e1254` | 91:nfc, 95:clean_unicode, 103:strip_html, 109:collapse_repeats, 113:compress_ws, 119:is_gibberish, 139:lang_ok, 158:should_filter_safety, 181:scrub_pii, 191:split_mc4_ja, 215:strip_ja_metadata, 230:process_line, 288:run_file, 322:dedup_streaming, 353:_shingle_hashes, 372:near_dedup_minhash, 410:jaccard, 421:main
`scripts/clean_corpus_v2.py` | 165 | 2339 | `5f943a6732d6` | 50:line_score_ok, 75:main
`scripts/clean_dedup_corpus_180b.py` | 955 | 16684 | `c1440944d014` | 148:FastMinHashLSH, 210:load_old_decoder, 217:detect_lang_6, 268:repair_mojibake, 276:scrub_prose_attributes, 400:is_broken_ocr_table, 412:scrub_parallel_doc, 483:scrub_intra_doc_repetition, 550:build_holdout_13gram_index, 579:has_holdout_contamination, 591:iter_zst_docs, 635:route_bucket, 673:main
`scripts/clean_en.py` | 50 | 778 | `0b9f899401ac` | 15:has_adult, 17:has_gambling, 19:has_spam, 22:classify, 33:clean_file
`scripts/clean_ja.py` | 66 | 997 | `40ca1ac4a4a4` | 15:is_pure_chinese, 20:has_adult, 22:has_gambling, 24:has_spam, 28:classify
`scripts/clean_mc4_id.py` | 187 | 2142 | `7a186aa7f9b5` | 39:count_indonesian_chars, 44:count_non_latin, 49:count_urls, 53:is_too_short, 57:is_adult, 62:is_gambling, 67:is_seo_spam, 76:is_url_dominated, 84:is_non_indonesian, 90:is_comment_only, 106:classify_line, 124:main
`scripts/clean_mc4_ja.py` | 244 | 2850 | `ff18c15ffca9` | 49:count_japanese_chars, 54:count_korean_chars, 59:count_urls, 64:count_english_chars, 69:is_adult, 75:is_gambling, 81:is_seo_spam, 88:is_url_dominated, 97:is_non_japanese, 107:has_korean, 112:is_too_short, 117:is_too_long, 122:is_pure_chinese, 137:has_html_entities, 142:is_ecommerce_junk, 153:classify_line, 182:main
`scripts/clean_parallel_tsv.py` | 137 | 1702 | `90ed7b0c3b7b` | 24:numbers_ok, 42:main
`scripts/clean_pretrain_corpus.py` | 663 | 7568 | `98e9d37024d5` | 73:BucketRules, 81:ProgressState, 97:parse_args, 155:default_state_path, 159:partial_output_path, 163:compute_summary, 175:write_summary, 200:validate_resume_state, 225:write_resume_state, 257:load_resume_state, 262:format_bytes, 274:format_duration, 283:emit_progress, 318:normalize_text, 323:classify_bucket, 332:symbol_ratio, 344:alnum_ratio, 351:repeated_token_ratio, 359:looks_like_discussion_fragment, 366:reject_reason, 417:cleaned_line, 424:iter_corpus_files, 432:process_file, 547:main
`scripts/clean_translation_quality.py` | 162 | 1686 | `bcbf5b74e4fa` | 30:has_ja, 35:has_lat, 39:is_mojibake, 44:looks_placeholder, 49:looks_code_or_ui, 56:clean_sft, 98:clean_dpo, 130:write, 136:main
`scripts/clean_v4_seven_layer.py` | 741 | 11603 | `f841d2d79c63` | 56:FastMinHash64, 96:load_holdout_13grams, 145:is_holdout_contaminated, 159:trim_to_last_sentence, 179:repair_prose_v4, 469:repair_code_v4, 537:main
`scripts/code11/audit_unified_release.py` | 136 | 1814 | `cdc30b76d119` | 28:sha256_file, 33:audit
`scripts/code11/build_balanced_evals.py` | 569 | 7427 | `71dc583e3360` | 37:clean_str, 41:stable_key, 45:load_blocked_context, 64:build_repo_evals, 387:carve_non_repo_dpo_eval, 463:carve_non_repo_rl_eval, 525:write_jsonl, 534:main
`scripts/code11/build_fact_trans_anchors.py` | 643 | 8833 | `5bca75ac6a15` | 42:clean, 46:parse_sft_chat, 58:load_blocklists, 114:extract_qid, 118:build_fact_anchors, 388:_split_sents, 396:build_translation_anchors, 608:write_jsonl, 617:main
`scripts/code11/build_v71_dpo_bugfix.py` | 740 | 14068 | `fffa02b5f3c8` | 67:order_dpo_row, 80:dpo_key, 85:dpo_prompt_chosen_key, 89:load_blocklists, 143:build_synth_tsx_ui_dpo_rows, 339:main
`scripts/code11/build_v71_eval_holdouts.py` | 761 | 13848 | `941aca99f925` | 65:write_jsonl_atomic, 78:write_json_atomic, 91:order_sft_row, 104:tier_for, 112:collect_existing_v70_train_repos, 128:collect_existing_paired, 142:select_tsx_holdout_tickets, 217:build_ui_rules_eval_suite, 514:build_heldout_sft_eval, 652:main
`scripts/code11/build_v71_rl_bugfix.py` | 864 | 15189 | `f5165585d28d` | 75:rl_tier_for, 84:order_rl_row, 100:load_blocklists, 193:build_synth_tsx_ui_rl_rows, 360:main
`scripts/code11/build_v71_sft_bugfix.py` | 973 | 16620 | `6360ebd77961` | 67:sha256_file, 72:write_jsonl_atomic, 85:write_json_atomic, 98:order_sft_row, 111:tier_for, 119:load_blocklists, 173:pick_anchor_symbol, 190:make_distractor_paths, 236:make_typecheck_error, 246:make_test_fail_error, 269:build_synth_tsx_ui_train_rows, 533:main
`scripts/code11/check_merge.py` | 40 | 1053 | `71855e2fa045` | 7:check
`scripts/code11/compacted_steps.py` | 799 | 12418 | `fa8881ae54a1` | 59:clean, 63:load_paired_tasks, 70:build_diff_outline, 102:render_truthful_hunk_outline, 117:build_tarball_ast_outline_rows, 298:build_pr_compacted_rows, 628:_xml_param, 633:_convert_openhands_xml_to_json, 676:build_openhands_json_trajectories, 761:write_jsonl, 770:main
`scripts/code11/component_rows.py` | 40 | 1275 | `7bfb55d30460` | 8:main
`scripts/code11/corpus.py` | 77 | 2812 | `a71b35deef7e` | 14:digest, 15:eval_repo, 16:native, 21:index, 30:collect
`scripts/code11/early_sources.py` | 32 | 959 | `696a4f96bf6b` | 6:main
`scripts/code11/fill_eval.py` | 49 | 1666 | `ed4df1dca4b0` | 10:pinned, 17:main
`scripts/code11/fill_lang_gaps.py` | 288 | 4053 | `8e39b20b5504` | 33:clean, 37:build_python_plans, 115:build_python_review_dpo, 167:build_rl_localize_py_tsx, 259:write_jsonl, 268:main
`scripts/code11/finish_corpus.py` | 21 | 340 | `6b23e6f94288` | 10:main
`scripts/code11/localize_rl.py` | 30 | 999 | `08a5431005f3` | 6:main
`scripts/code11/long_eval.py` | 25 | 884 | `9cc1c172263f` | 10:main
`scripts/code11/paired_eval.py` | 32 | 825 | `97de94b60570` | 12:main
`scripts/code11/publish.py` | 57 | 1333 | `b87cf3a18747` | 10:sha, 12:main
`scripts/code11/reconcile.py` | 32 | 727 | `783d37930ea3` | 7:main
`scripts/code11/repair_plans.py` | 26 | 1054 | `c38e8a0dd602` | 9:main
`scripts/code11/repo_reward.py` | 33 | 1376 | `69a56eb06533` | 5:reward
`scripts/code11/repo_steps.py` | 45 | 1489 | `5966ad6aba17` | 12:main
`scripts/code11/reservations.py` | 20 | 333 | `c4953d389ffd` | 8:main
`scripts/code11/residual_tasks.py` | 39 | 1591 | `e0153661fa94` | 11:main
`scripts/code11/resume.py` | 48 | 1429 | `3b48014b8982` | 10:tensor_header, 23:settings
`scripts/code11/review_pairs.py` | 36 | 975 | `43916fbcc2cf` | 10:main
`scripts/code11/seal_v71_code_bugfix.py` | 434 | 7957 | `3d99918a4a60` | 45:sha256_file, 50:verify_sha256sums, 61:read_jsonl, 70:write_jsonl_atomic, 83:write_text_atomic, 95:tier_sft_dpo, 99:tier_rl, 103:main
`scripts/code11/tickets.py` | 84 | 3547 | `03a97fc0ea2f` | 11:compact, 13:sections, 14:safe, 15:main
`scripts/code11/trajectories.py` | 25 | 941 | `23099e6b0f89` | 6:main
`scripts/code11/tsx_snapshots.py` | 171 | 3479 | `f4ab0d9d4d56` | 26:session, 32:excluded, 44:inventory, 65:candidates, 81:fetch, 92:extract, 130:main
`scripts/code11/unify_release.py` | 575 | 7641 | `26bc90e1b1fb` | 34:sha256_file, 39:stable_rank, 43:order_row, 62:collect_global_eval_blocks, 104:unify_sft, 228:unify_dpo, 328:unify_rl, 543:_atomic_publish, 557:main
`scripts/colab_run.ipynb` | 594 | — | `89ea5262188a` | JSON dict
`scripts/colab_run_pipeline.ipynb` | 305 | — | `a0679fb902aa` | JSON dict
`scripts/colab_run_sft.ipynb` | 473 | — | `638a42ebbae1` | JSON dict
`scripts/compile_clkt_plan.py` | 360 | 5575 | `fed99b4329a9` | 36:_portable_path, 45:validate_indexed_shards, 107:validate_plan, 124:allocate_integer_tokens, 143:emit_curriculum, 154:compile_plan, 299:main
`scripts/convert_to_gguf.py` | 430 | 7493 | `60a10ee4b4db` | 88:read_safetensors, 112:detect_arch, 174:read_vocab, 198:_f32_to_bf16_u16, 211:_permute_interleaved_to_neox_2d, 219:_permute_interleaved_to_neox_1d, 225:build_tensor_list, 265:main
`scripts/deep_clean.py` | 134 | 1850 | `fdfa9ad977a1` | 31:has_strong, 33:has_weak, 36:is_en_adult, 41:is_en_gambling, 69:is_ja_adult, 74:is_ja_gambling, 83:clean_file
`scripts/download_gdrive.py` | 251 | 3896 | `e6a2483e36d0` | 38:die, 43:connect, 59:_escape_drive_q, 63:find_remote_zip, 76:download, 110:safe_extract_zip, 134:validate_stage_files, 164:main
`scripts/dpo_onpolicy_generate.py` | 451 | 5984 | `388b6e257571` | 54:norm_key, 58:clean_generation, 70:InferRunner, 195:score_batch, 228:load_stratified_pool, 275:self_test, 285:main
`scripts/estimate_crawl_yield.py` | 229 | 2979 | `8401eb316a0b` | 69:fetch, 83:collect_articles, 102:extract_text, 120:measure_site, 148:selftest, 175:main
`scripts/eval_6lang_suite.py` | 426 | 7743 | `34bd472f1e3b` | 50:_load_jsonl, 54:evaluate_mc_and_greedy_suite, 178:aggregate_language_consistency, 216:format_suite_markdown, 264:_run_subprocess, 269:main
`scripts/eval_crosslingual_transfer.py` | 1465 | 21463 | `340a144b9903` | 53:compute_eval_cache_key, 109:check_language_compliance, 196:grade_prediction, 246:format_probe_prompt, 262:_run_persistent_infer_batch, 422:_run_persistent_score_batch, 557:_candidate_prefix_for_lang, 562:run_mc_scoring, 657:summarize_mc_scores, 768:run_probe, 917:collapse_predictions_to_fact_rows, 944:transfer_matrix, 982:summarize_matrix, 1005:bootstrap_by_group, 1047:compare_on_shared_known, 1076:classify_eval_gate, 1152:write_report, 1305:_load_jsonl, 1309:main
`scripts/eval_dapt_retention.py` | 303 | 4812 | `0ec7fe837c56` | 43:_load_jsonl, 47:_continuation_token_count, 58:evaluate_retention_checkpoint, 149:compare_retention, 205:format_retention_markdown, 252:main
`scripts/eval_facts.py` | 736 | 11069 | `cfad2bc1a728` | 80:has_ja, 84:has_lat, 88:tokenize, 100:content_hit, 109:nfkc_text, 113:strip_diacritics, 117:canonical_number, 134:normalize_text, 151:make_lookup_forms, 169:alias_forms, 193:value_aliases, 219:normalize_value, 226:attr_ok, 236:value_hit, 248:detect_marker_categories, 258:_subject_field, 268:build_indexes, 294:alias_matches_prediction, 314:detect_value_matches, 329:choose_predicted_category, 344:subject_binding_ok, 391:classify_error, 419:blank_stats, 435:pct, 439:sample_rows, 467:main
`scripts/eval_multiskill.py` | 330 | 4820 | `a9507d365224` | 58:split_turn, 72:extract_prompt_and_gold, 95:_normalize_digits, 101:_extract_last_number, 106:_canonical_num, 116:match_any_gold, 140:_resolve_target_lang, 149:score, 196:main
`scripts/eval_ntp_phase.py` | 624 | 9211 | `230a076a53ba` | 49:build_longctx_prompt, 60:build_clkt_evidence_prompt, 143:run_infer_one, 221:check_hit, 232:format_markdown_report, 275:upload_report_file, 294:run_clkt_evidence_eval, 484:main
`scripts/eval_translation.py` | 275 | 4209 | `9a5a7e0b9617` | 42:has_ja, 46:gen_lang, 50:_tokenize, 56:_n_grams, 60:corpus_bleu, 83:chrF, 99:numbers_of, 103:sig, 108:main
`scripts/expand_wikidata_facts.py` | 285 | 4601 | `46f69d05a0d7` | 99:sparql, 122:build_query, 163:norm, 167:clean_number, 175:harvest, 237:main
`scripts/fetch_all_code_latest_2026.py` | 435 | 7166 | `e62946ecf6a0` | 220:is_clean_code_text, 238:sparse_clone_and_extract, 306:stream_hf_code, 360:main
`scripts/fetch_capital_admin_v2.py` | 183 | 2607 | `c327741eb695` | 29:sparql, 47:qid_of, 51:norm_ws, 55:rank_value, 60:main
`scripts/fetch_ceiling_datasets.py` | 547 | 9870 | `9a6cbadd229e` | 45:load_gsm8k_test_fingerprints, 62:step1_gsm8k_ja_and_metamath, 209:step2_phi_code_exercises, 319:step3_science_multiturn_abstention, 428:step4_kftt_and_mgsm_eval, 495:step5_write_midtrain_addons, 533:main
`scripts/fetch_corpus.py` | 340 | 5384 | `6ba211b4549c` | 51:Spec, 68:_extract_code_contests, 84:_extract_pair_st, 92:_extract_pair_tr, 173:pair_ok, 203:doc_ok, 227:clean_doc, 235:clean_pair, 246:main
`scripts/fetch_crossicpt_wiki_qid.py` | 461 | 6807 | `13acce44ad01` | 84:http_get_json, 97:fetch_vital_links, 126:resolve_qids_and_langlinks, 202:fetch_intro_batch, 237:fetch_full_article_one, 260:main
`scripts/fetch_culturax.py` | 111 | 1486 | `26e49847fa4b` | 30:doc_ok, 41:main
`scripts/fetch_gsm8k.py` | 41 | 459 | `bbc1dd850c29` | 18:pull, 29:main
`scripts/fetch_natural_128k_batch1.py` | 371 | 5836 | `f36b5fbf78ac` | 42:load_hf_token, 50:detect_lang_6, 95:clean_text, 99:fetch_hindawi_arabic_uncut, 166:fetch_medrag_medical_textbooks, 208:_collect_nested_text, 225:fetch_openstax_uncut_textbooks, 264:fetch_doab_multilingual_uncut, 340:main
`scripts/fetch_natural_128k_books.py` | 216 | 3534 | `ff18502b6284` | 39:load_hf_token, 49:iter_hf_records, 102:fetch_uncut_single_books, 168:main
`scripts/fetch_nllb_enid.py` | 95 | 1119 | `f99828e1d307` | 33:download, 44:extract, 76:main
`scripts/fetch_parallel.py` | 216 | 2843 | `112df6d184a7` | 54:has_ja, 59:bad_text, 67:light_pair_ok, 89:stream_bz2_lines, 103:load_tatoeba_sentences, 118:fetch_tatoeba, 151:fetch_opus, 192:main
`scripts/fetch_parallel_enja.py` | 206 | 2608 | `9f4e6df710eb` | 52:has_ja, 57:good_pair, 88:_stream_bz2, 96:fetch_tatoeba, 143:_moses_pairs, 157:fetch_opus, 175:main
`scripts/fetch_regional_theses_128k.py` | 272 | 4307 | `6a440f1e468f` | 86:http_get, 92:clean_academic_pdf_text, 114:extract_pdf_file, 133:fetch_whole_wikibooks, 197:harvest_oai_pmh_metadata, 234:main
`scripts/fetch_science_2026_delta.py` | 217 | 3363 | `b68167686f8d` | 50:http_get_text, 56:reconstruct_openalex_abstract, 74:fetch_arxiv_2024_2026, 124:is_openalex_spam, 129:fetch_openalex_multilingual_2024_2026, 187:main
`scripts/fetch_starcoder_extra.py` | 113 | 1336 | `065a0d8fb8b7` | 30:code_ok, 52:main
`scripts/fetch_tatoeba_enid.py` | 153 | 1757 | `c9f5664ff35f` | 51:is_good_enid, 69:load_bz2_lines, 78:main
`scripts/fetch_tatoeba_enja.py` | 156 | 1823 | `4fcbd26d7950` | 47:is_good_enja, 69:load_bz2_lines, 79:main
`scripts/fetch_wikidata_facts.py` | 182 | 3128 | `6e13f24bccba` | 103:sparql, 125:make_query, 135:fetch_bilingual, 148:main
`scripts/fetch_wikidata_facts_tier1.py` | 446 | 6478 | `3b258c5a8290` | 71:sparql, 93:qid_of, 98:norm_ws, 102:clean_numeric, 113:parse_wd_time, 120:format_date, 146:rank_value, 152:fetch_statements, 179:fetch_labels, 205:fetch_aliases, 247:apply_known_fixes, 267:main
`scripts/fetch_wikidata_facts_trilingual.py` | 199 | 2504 | `e70765ad0bc5` | 61:sparql, 83:make_query, 94:clean_numeric, 105:fetch_trilingual, 123:fix_trilingual_rows, 151:main
`scripts/fill_domain_6lang_gaps.py` | 714 | 11617 | `034493dc7cd5` | 186:http_get_json, 199:hapus_dir_safe, 211:clean_text_v4, 225:reconstruct_abstract, 246:fetch_openalex_domain, 329:fetch_wiki_6lang_topic, 384:build_wiki_6lang_domain, 483:build_progit_6lang, 591:fetch_id_wikibooks, 651:main
`scripts/filter_code_instruct_aligned.py` | 173 | 2370 | `32480f0b5212` | 66:main
`scripts/filter_parallel_labse.py` | 197 | 2841 | `d38a9503752d` | 36:validate_parallel_pair, 64:_resolve, 69:main
`scripts/filter_parallel_v2.py` | 239 | 3050 | `5a31e11dcda2` | 61:text_junk, 76:get_numbers, 92:numbers_ok, 102:main
`scripts/final_polish_v21.py` | 460 | 8269 | `7e57228a5813` | 63:iter_docs_streaming, 80:fix_hyphen_flex, 91:collapse_spam_runs_safe, 104:strip_extra_boiler_lines, 114:script_ratios, 134:openalex_body_lang, 141:polish_fresh_2026, 268:polish_natural_64k_128k, 373:polish_clean_pilot_4k_32k, 439:main
`scripts/finalize_v9.sh` | 91 | 2001 | `6af2388066fe` | —
`scripts/fix_cuda_compile.py` | 140 | 1777 | `e2252293c318` | —
`scripts/infer_gpu.py` | 838 | 12414 | `f3b31cb69304` | 67:load_safetensors_torch, 103:resolve_device_and_dtype, 143:rms_norm, 149:apply_rope_interleaved, 167:TierATransformerGPU, 393:_format_topk_probs, 409:_apply_rep_penalty_and_hard_block, 443:_sample_next, 472:generate_one, 553:score_candidates_batched, 631:_resolve_vocab_dir, 646:main
`scripts/inspect_clkt.py` | 638 | 8229 | `68a13c9368f5` | 70:_tag_to_lang, 76:_infer_lang_from_text, 117:_infer_domain, 138:_iter_txt_file, 183:_iter_jsonl_file, 223:iter_records, 243:classify_relation, 395:aggregate, 600:main
`scripts/inspect_full_3d_matrix.py` | 592 | 9826 | `f7626e64d303` | 96:classify_txt_doc, 170:verify_zstidx, 196:NativeWorker, 271:scan_all_prepared_txt, 338:add_cubes, 345:main
`scripts/integrate_korpus_bahasa_into_180b.py` | 1089 | 19984 | `f05a39727355` | 181:strip_all_special_tags, 186:scrub_prose_piece, 265:scrub_code_doc, 304:dedup_doc_paragraphs, 348:doc_hash, 353:split_bucket_for_group, 365:seed_existing_dedup, 414:parse_semgrep_rules, 462:parse_nuclei_rule, 495:parse_yara_rules, 524:render_rule_qa, 571:extract_owasp_parallel_key, 642:main
`scripts/kaggle_fix_build.py` | 202 | 2761 | `ddf57821df44` | —
`scripts/kaggle_gsm8k_translate.py` | 94 | 1318 | `9c945763701d` | 21:main
`scripts/kaggle_labse_filter.py` | 150 | 1994 | `4867d52019cf` | 30:_clean_field, 34:main
`scripts/kaggle_nllb33b_jaid.py` | 135 | 1890 | `7e1bed572060` | 24:main
`scripts/kaggle_nllb_jaid_distill.py` | 115 | 1594 | `abb647b7dec8` | 23:main
`scripts/kaggle_patch_sources.py` | 334 | 4625 | `3c431d0a30b3` | —
`scripts/kaggle_run.sh` | 59 | 1067 | `c8e4e74a530c` | —
`scripts/kaggle_setup.sh` | 105 | 2213 | `054d829e2d9f` | —
`scripts/kaggle_translation_eval.py` | 105 | 1639 | `3cd1b65529a9` | 23:chrf_char, 37:main
`scripts/kaggle_update_sources.py` | 934 | 77329 | `30e6b4550260` | —
`scripts/launch_ddp.sh` | 114 | 1795 | `b8a82f206f50` | —
`scripts/make_smoke_corpus.sh` | 48 | 856 | `6abe4fa554f8` | —
`scripts/measure_bytes_per_token.py` | 88 | 1137 | `57a3eabe7724` | 27:main
`scripts/merge_v8_into_v9.sh` | 68 | 1277 | `469707c6d944` | —
`scripts/polish_v4_final.py` | 184 | 2515 | `ef220ab5cff5` | 32:fix_doc_fast, 129:main
`scripts/posttrain_v4_dpo_upgrade.py` | 265 | 4466 | `2f646c32fec3` | 29:norm_key, 33:sha256_file, 41:generate_abstention_dpo, 172:main
`scripts/posttrain_v4_rl_rebalance.py` | 297 | 4598 | `7625c2584095` | 29:norm_key, 33:sha256_file, 41:generate_abstention_rl, 120:mine_extra_trans_rl, 169:classify_rl, 185:main
`scripts/posttrain_v4_sft_prune.py` | 557 | 8399 | `2566f940a174` | 35:norm_prompt, 42:extract_ua, 51:sha256_file, 59:generate_abstention_dataset, 318:quality_score, 359:is_clean, 377:main
`scripts/posttrain_v5_gold_sterilize.py` | 1339 | 20930 | `17b4774ef96e` | 86:build_and_load_cpp_bpe, 213:sanitize_scalar_str, 222:sanitize_obj, 232:clean_prose_parens, 254:diversify_grounded_answer, 285:strip_lockfile_diffs, 310:detect_trans_direction, 328:extract_trans_source_body, 342:translation_pair_ok, 374:norm_key, 378:norm_sft_prompt, 384:has_ngram_loop, 394:has_dup_sentences, 401:clean_text_ok, 423:sha256_file, 431:write_jsonl_atomic, 442:clean_sft_chat_parens, 454:harvest_pure_ja_wiki_encyc, 559:sterilize_sft, 828:sterilize_dpo, 1071:sterilize_rl_row, 1178:sterilize_rl, 1306:write_mode_b_readme, 1329:main
`scripts/posttrain_v5_multiscale.py` | 1527 | 24867 | `c93baab83c36` | 73:approx_toks, 80:len_tier, 90:norm_key, 94:norm_sft_prompt, 100:has_ngram_loop, 110:has_dup_sentences, 117:clean_text_ok, 139:sha256_file, 151:infer_topic_en, 164:infer_topic_ja, 174:load_coherent_wiki_articles, 256:load_parallel_sentences, 297:build_numbered_multiparagraph_translations, 355:extract_code11_multifile_prs, 442:load_wikidata_facts, 468:format_grounded_fact, 520:build_sft_v5, 974:build_dpo_v5, 1212:build_rl_v5, 1514:main
`scripts/posttrain_v5_true_ceiling.py` | 1667 | 29794 | `a8bf22941c68` | 121:bpe_sft_len, 126:bpe_dpo_len, 131:bpe_rl_plen, 136:prose_micro_ok, 154:load_definitional_wiki_pools, 241:load_safe_wikidata_facts, 281:build_pillar1_encyclopedia, 532:build_context_to_target_bpe, 567:build_pillar2_facts_and_abstention, 770:perturb_numeric_answer, 791:build_pillar3_math, 1015:extract_balanced_tsx_block, 1063:degrade_tsx_block, 1079:build_pillar4_tsx_and_agentic, 1322:build_pillar5_translation, 1473:main
`scripts/posttrain_v5_true_ceiling_finalize.py` | 326 | 5594 | `35bad2f84e2e` | 55:extract_src_body, 63:strict_prose_ok, 76:main
`scripts/posttrain_v5_zero_defect_seal.py` | 415 | 6978 | `ca07cf537126` | 51:fix_think_typos, 57:trans_micro_strict_ok, 72:main
`scripts/preflight_pretrain.py` | 512 | 8681 | `5741cf83311b` | 75:check, 83:warn, 87:_resolve, 92:load_merges_from_text, 112:_read_exact, 119:load_merges_from_bin, 147:main
`scripts/prepare_clkt_proof_data.py` | 492 | 7637 | `76d039c3b81e` | 69:download_wiki_prose, 137:download_multiparallel_groups, 238:_materialize_arm, 423:main
`scripts/prepare_dpo_enja.py` | 144 | 1615 | `d2d15148cb42` | 27:is_bad, 52:max_len_repeat, 62:infer_lang, 94:main
`scripts/prepare_pretrain_corpus.py` | 124 | 1321 | `92090b7cb399` | 44:main
`scripts/prepare_rl_coding.py` | 142 | 2150 | `fa7618574901` | 24:sum_of_two, 31:sum_of_list, 39:count_even, 47:max_of_nums, 55:arithmetic, 63:compare, 72:absolute_diff, 110:main
`scripts/prepare_sft_coding.py` | 166 | 2654 | `fde11dddd598` | 25:_read_ints, 31:sum_of_two, 39:sum_of_list, 49:count_even, 59:max_of_nums, 69:arithmetic, 77:compare, 88:absolute_diff, 127:main
`scripts/prepare_sft_enja.py` | 191 | 2226 | `d0b0b7e4eab7` | 40:split_parts, 54:normalize_sf_ja, 59:is_untranslated, 72:main
`scripts/prepare_sft_smoke_mix.py` | 128 | 1788 | `bf69879654c2` | 43:v6_ok, 69:main
`scripts/prepare_sft_translation_dominant.py` | 323 | 4043 | `1cdff09d2cdf` | 42:parse_csv_list, 46:parse_category_set, 50:resolve_clean_or_root, 60:resolve_output_dir, 67:extract_text, 74:parse_json_line, 81:load_jsonl, 89:load_translation_rows, 100:load_fact_rows, 110:load_extra_fact_rows, 133:dedupe_rows, 145:partition_extra_facts, 162:take_weighted_rows, 176:select_fact_rows, 232:write_jsonl, 238:main
`scripts/prepare_translation_enja.py` | 521 | 7526 | `b382807ebb1b` | 64:is_good_pair, 87:generate_synthetic_pairs, 166:format_sft_sample, 181:format_dpo_sample, 219:try_download_tatoeba, 285:main, 392:generate_programmatic_pairs
`scripts/prepare_translation_focused.py` | 162 | 2266 | `293172d2b73a` | 22:main
`scripts/rebalance_6tier_domains_fertility.py` | 404 | 6831 | `fe3e19039205` | 54:rm_tree_force, 66:clean_md_or_po_doc, 94:harvest_github_multilingual_tech_books, 202:main
`scripts/rebuild_sft.sh` | 47 | 1205 | `4984469c86c7` | —
`scripts/refetch_fix_cats.py` | 229 | 3953 | `57f7d911f99f` | 36:sparql, 53:qid_of, 57:norm_ws, 61:rank_value, 66:parse_wd_time, 71:format_date, 94:fetch_labels, 116:main
`scripts/report_clkt.py` | 361 | 6067 | `270f7c5d0947` | 34:_paired_bootstrap_delta, 80:decide_scale_gate, 294:write_decision_markdown, 336:main
`scripts/rl_verifier.py` | 421 | 5218 | `488cf18c6213` | 56:strip_think, 60:extract_code, 74:_make_preexec, 104:run_code, 168:extract_last_boxed, 191:strip_polite_suffixes, 199:norm_answer, 207:norm_number, 216:math_reward, 245:load_test_bank, 286:code_reward, 304:assert_reward, 317:is_coding_task, 328:score_record, 347:main
`scripts/run_1b_opt.sh` | 313 | 5906 | `82cd6ae6463f` | —
`scripts/run_bpe_after_corpus.sh` | 53 | 791 | `6cbc219f7259` | —
`scripts/run_clkt_pilot.py` | 616 | 9922 | `cdbfc53e41be` | 87:_select_arm_edges, 134:_materialize_arm_corpus, 305:build_pilot_suite, 543:compute_pilot_deltas, 553:main
`scripts/run_clkt_proof_150usd.sh` | 242 | 4947 | `9af4bf04ebfe` | —
`scripts/run_clkt_proof_v2.sh` | 270 | 6439 | `157a10b550f1` | —
`scripts/run_corpus_rebuild.sh` | 26 | 402 | `39d9715c9a58` | —
`scripts/run_crossicpt_mini_exp.sh` | 278 | 6013 | `37ee00a74d4f` | —
`scripts/run_demo_eval.py` | 341 | 5058 | `6304aeeccc13` | 39:has_ja, 43:has_latin, 47:norm, 52:chrf, 72:value_hit, 87:build_prompt, 91:run_infer, 116:run_gguf, 146:pick_facts, 183:pick_trans, 204:clip, 209:main
`scripts/run_enja_pipeline.sh` | 49 | 970 | `19493dbf1e4b` | —
`scripts/run_facts_balanced.sh` | 353 | 7714 | `dd1641bdbd29` | —
`scripts/run_facts_sft.sh` | 151 | 3116 | `e201b202a3c5` | —
`scripts/run_mixed_sft.sh` | 121 | 2236 | `f6a7df0ce81d` | —
`scripts/run_parallel_enja.sh` | 50 | 998 | `da5ccc633b70` | —
`scripts/run_pretrain_continued.py` | 81 | 960 | `8ee220d402ee` | —
`scripts/run_rl.sh` | 107 | 1718 | `aa9232479b27` | —
`scripts/run_rl_pipeline.sh` | 167 | 3331 | `21718955f27f` | —
`scripts/run_smoke_1b.sh` | 121 | 2234 | `c493b68a3aba` | —
`scripts/run_smoke_vast_15usd.sh` | 159 | 3414 | `0083d0f2df10` | —
`scripts/scan_tok_u16.cs` | 457 | 7055 | `de63fed20a2c` | —
`scripts/scrub_all_prepared_v2.py` | 800 | 14084 | `74138eb97f26` | 120:clean_mdn_markdown, 180:unwrap_hindawi_ar, 204:stitch_medrag_book, 267:fix_hyphen_wraps, 278:unwrap_hard_wrapped_prose, 312:scrub_book_prose, 371:collapse_repo_licenses, 391:scrub_natural_64k_128k, 516:restructure_and_scrub_mdn_parallel, 573:scrub_fresh_2026, 678:regenerate_spotless_sample_10mb, 772:main
`scripts/seal_216_fertility_local.py` | 514 | 10523 | `e13896de08d9` | 90:detect_native_domain, 103:load_tok_bytes, 109:load_existing_hashes, 123:scan_shard_for_domains, 217:pack_to_all_6_tiers_exact, 288:build_local_cybersec_and_parallel_boost, 306:main
`scripts/stream_supplement_zh_ar_gpu.py` | 120 | 1836 | `f3c562d89e11` | 39:tier_for_tokens, 48:stream_hf_fineweb2, 106:main
`scripts/surgical_scrubber_v3.py` | 500 | 9126 | `966b87bf88c8` | 89:is_non_english_european, 98:normalize_ws_and_fences, 117:unwrap_aggressive_prose, 157:resolve_mdn_any_xref, 169:clean_mdn_parallel_v3, 242:is_url_spam, 252:scrub_all_v3
`scripts/test_clkt_builders.py` | 255 | 4685 | `836e7b672f62` | 42:TestP2DirectedMixingAndDeficits, 103:TestP2WikidataAnchorsScrubberAndIndexedShard, 201:TestCrossICPTChunkingAndPhaseSpecs
`scripts/test_clkt_p5.py` | 244 | 4840 | `ad494f088fcf` | 27:_make_fact_rows, 50:TestP5EvidenceQAAndSFTBuilder, 168:TestP5DecisionGate
`scripts/test_clkt_plan.py` | 453 | 9916 | `283d5b1be608` | 25:TestP4PlanCompilerAndLauncher
`scripts/test_crosslingual_transfer.py` | 681 | 13306 | `384b72adfc10` | 37:TestP0SchemaAndCounters, 70:TestP1HoldoutAndLeakageAudit, 243:TestP1EvaluatorAcceptance
`scripts/test_stage4_stage6_eval.py` | 226 | 4302 | `9a295c89f2a5` | 32:TestStage4AndStage6Upgrades
`scripts/test_vast_balance_guard.py` | 133 | 1981 | `9dda67b3b3db` | 16:_FakeResponse, 22:BalanceGuardTests
`scripts/topup_6tier_fertility_216.py` | 396 | 6495 | `97f2775e7409` | 46:fetch_one_wiki_extract, 76:fetch_titles_parallel, 88:fetch_category_deep, 132:load_existing_hashes, 146:main
`scripts/train_pipeline.py` | 766 | 12598 | `5704482252f9` | 32:detect_min_vram_mib, 45:detect_environment, 53:find_work_dir, 58:checkpoint_exists, 62:_step_num, 67:run_stage, 109:build_pretrain_cmd, 174:build_sft_cmd, 225:build_dpo_cmd, 298:canonical_experiment_cli, 315:stage_already_done, 345:write_pipeline_run_json, 432:main
`scripts/typescript_addon/Dockerfile` | 6 | — | `0ed9b154a017` | —
`scripts/typescript_addon/blocks.cjs` | 23 | 457 | `337efa994011` | —
`scripts/typescript_addon/build_contracts.py` | 52 | 944 | `64d34a6d3348` | 12:build
`scripts/typescript_addon/build_exercises.py` | 85 | 1777 | `3e17df6fc69d` | 20:leaves, 26:main
`scripts/typescript_addon/check_types.cjs` | 8 | 229 | `c6362ee8d8d2` | —
`scripts/typescript_addon/collect.py` | 119 | 1844 | `68a84fbb5dc4` | 17:digest, 21:write_row, 25:main
`scripts/typescript_addon/contracts.py` | 64 | 2535 | `d84eb90690e2` | —
`scripts/typescript_addon/count_tokens.cpp` | 24 | 273 | `7dde6f196aad` | 6:main
`scripts/typescript_addon/expand_sft.py` | 73 | 2715 | `25fa6bc98b55` | 12:key, 15:main
`scripts/typescript_addon/length_api.cpp` | 6 | 100 | `c497e069e6d4` | —
`scripts/typescript_addon/merge_posttrain.py` | 105 | 2250 | `061af9d83840` | 16:h, 19:prompt, 25:qhash, 28:inventory, 36:fields, 42:valid, 50:texts, 56:heldout, 59:main
`scripts/typescript_addon/mine_history.py` | 81 | 2095 | `ceaa47635a3d` | 16:git, 20:eligible, 24:main
`scripts/typescript_addon/mine_types.py` | 53 | 1567 | `71538e3e4da2` | 6:main
`scripts/typescript_addon/mine_unit_cases.py` | 61 | 1509 | `c0106e285a9f` | 10:literal, 16:main
`scripts/typescript_addon/overlay.py` | 37 | 744 | `cc2e61edd4c5` | 6:main
`scripts/typescript_addon/package.py` | 50 | 1112 | `f61f8dc8a8c5` | 11:package
`scripts/typescript_addon/publish_sft_v3.py` | 36 | 1047 | `98c93c2a9801` | 8:main
`scripts/typescript_addon/runner.cjs` | 15 | 358 | `c6a936da6fd6` | —
`scripts/typescript_addon/sources.tsv` | 14 | — | `61bebe0cc87b` | —
`scripts/typescript_addon/verifier.py` | 787 | 13755 | `fd1b965c1d8f` | 39:run, 63:same, 67:verify_tool_call, 117:_strip_cot, 122:_has_ja, 126:_has_lat, 130:_norm_fact_text, 175:_anti_hack_multiplier, 195:verify_abstention_anchor, 219:_canonical_num, 232:verify_fact_anchor, 324:_chrf6, 345:verify_trans_anchor, 447:verify_honorific_anchor, 571:_check_css_syntax, 594:_check_unified_diff_hunks, 635:verify_web_ts_css, 737:main
`scripts/upload_gdrive.py` | 424 | 6627 | `6feca50b2ff2` | 25:find_token_file, 53:_write_token_safely, 82:get_credentials, 99:do_auth_flow, 126:_escape_drive_q, 129:upload_file_to_drive, 190:upload, 356:upload_eval_log
`scripts/vast_balance_guard.py` | 548 | 8332 | `44a14be67892` | 52:now_str, 56:_env_float, 66:_env_int, 76:log_msg, 91:fetch_credit, 113:destroy_instance, 144:run_cmd, 148:safe_tmux_kill, 157:pgrep, 162:kill_uploads, 187:read_train_state, 203:promote_final_checkpoints, 240:_resolve_stage_files, 255:fast_zip_and_upload, 350:trigger_emergency_save, 442:_read_api_key, 455:main
`scripts/vast_clkt_manager.py` | 363 | 5130 | `f679a4db0c50` | 33:load_api_key, 51:load_local_ssh_pubkey, 61:api_req, 83:cmd_balance, 91:cmd_instances, 103:cmd_search, 130:cmd_rent, 158:cmd_attach_ssh, 167:cmd_status, 184:cmd_destroy, 190:_ssh_base_args, 201:_sha256_file, 209:cmd_download_models, 320:main

## tools

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`tools/CMakeLists.txt` | 23 | — | `314162c8d8b8` | —
`tools/dataset_check.cpp` | 184 | 2883 | `2bf8ba5df95b` | 22:utf8_truncate_safe, 29:main
`tools/filter_audit_v9_posttrain.cpp` | 335 | 4706 | `e4c661d69235` | 18:append_utf8_cp, 36:parse_hex4, 51:parse_json_str, 94:skip_json_ws, 99:skip_json_value, 127:parse_json_top_level_strings, 154:get_kv, 159:ends_with_end_token_trimmed, 168:count_assistant_mask, 192:main
`tools/infer.cpp` | 793 | 11727 | `30674832f7c5` | 38:print_usage, 96:utf8_complete_prefix_len, 120:sanitize_utf8_token_display, 151:safe_argmax, 163:print_topk_probs, 211:check_strict_context, 229:stream_generate, 454:main
`tools/llama_runner.cpp` | 203 | 2852 | `33247a9cfae0` | 30:usage, 37:main
`tools/test_clkt_packer.cpp` | 611 | 11659 | `aff55be1c676` | 32:test_sha256, 80:verify_doc_mask_for_sequence, 117:test_packer_boundary_3900_plus_300, 152:test_packer_exact_4096_4097_and_empty, 172:test_indexed_shard_checksum_paired_guard_and_resume, 290:test_bug14_15_16_19_22_loader_invariants, 487:test_v2_multiparaphrase_and_warmstart_mixed, 603:main
`tools/train_bpe.cpp` | 207 | 3436 | `fa63a2ad949b` | 68:usage, 81:collect, 101:main

## transformer

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`transformer/CMakeLists.txt` | 19 | — | `3dca2d0eef31` | —
`transformer/adamw_cuda.cuh` | 259 | 3850 | `2fcda3d4e078` | 251:init_adamw_states
`transformer/arch_runtime.h` | 77 | 1234 | `3bf8d03e0e97` | 22:load
`transformer/lora.cpp` | 331 | 4049 | `6e4266a5d9f6` | 37:LoRAWeight::LoRAWeight, 44:LoRAWeight::normal_A, 50:LoRAWeight::zero_B, 54:LoRAWeight::apply, 77:LoRAAdapter::LoRAAdapter, 109:LoRAAdapter::apply_to_layer, 125:LoRAAdapter::save, 165:LoRAAdapter::load, 205:LoRAAdapter::total_params, 216:LoRAAdapter::size_mb, 220:LoRAAdapter::print_info, 233:LoRAAdapter::trainable_params, 247:LoRAAdapter::trainable_param_sizes, 265:LoRATrainer::LoRATrainer, 271:LoRATrainer::train, 290:LoRATrainer::train_on_device
`transformer/lora.h` | 162 | 1502 | `621e384483cd` | —
`transformer/model_config.cpp` | 401 | 5405 | `d3e464fa8029` | 282:ModelConfig::print, 311:ModelConfig::save, 354:ModelConfig::load, 395:ModelConfig::default_1b, 399:ModelConfig::default_100m
`transformer/model_config.h` | 95 | 1731 | `cefe5bd9ef72` | —
`transformer/muon_cuda.cuh` | 686 | 11071 | `3b684e85a4d8` | 65:f32_to_muon_ns, 66:muon_ns_to_f32, 71:f32_to_muon_ns, 72:muon_ns_to_f32, 76:muon_block_reduce_sum, 94:muon_compute_grad_scale, 112:muon_nesterov_norm_kernel, 158:muon_norm_cast_kernel, 224:muon_apply_update_kernel
`transformer/pretrain_dataset.cpp` | 2378 | 39499 | `44f188ef6950` | 21:PretrainDataset::PretrainDataset, 38:PretrainDataset::~PretrainDataset, 46:PretrainDataset::init, 71:clkt_json_get_str, 92:clkt_json_get_u64, 108:clkt_sha256_hex, 170:clkt_sha256_str, 174:clkt_json_get_bool, 185:clkt_json_get_double, 200:clkt_json_extract_delimited, 229:clkt_json_parse_u64_map, 252:lang_from_iso, 262:classify_file_budget_group, 284:PretrainDataset::parse_clkt_shard_array, 450:PretrainDataset::apply_phase_clkt_targets, 504:PretrainDataset::load_clkt_manifest_indexes, 664:PretrainDataset::clkt_committed_fact_exposures, 670:PretrainDataset::clkt_committed_total_fact_exposures, 677:PretrainDataset::clkt_committed_bucket_tokens, 683:PretrainDataset::reconcile_committed_batch, 712:PretrainDataset::report_clkt_quotas, 766:PretrainDataset::transition_phase, 792:PretrainDataset::save_sampler_state, 864:PretrainDataset::load_sampler_state, 955:PretrainDataset::advance_curriculum, 981:PretrainDataset::next_batch, 1103:file_uses_separator, 1120:vocab10_bpt, 1137:ctx_tier_name, 1149:detect_ctx_tier, 1210:target_ctx_tier_weights, 1265:PretrainDataset::discover_files, 1454:PretrainDataset::rebuild_distribution, 1555:PretrainDataset::update_lang_weights, 1621:PretrainDataset::prefetch_loop, 1661:PretrainDataset::select_clkt_file_by_deficit, 1788:PretrainDataset::load_shard, 2308:PretrainDataset::tokenize_line, 2320:PretrainDataset::print_info, 2337:TokenPacker::feed, 2341:TokenPacker::try_feed_pair, 2353:TokenPacker::feed_filler_pad, 2357:TokenPacker::pop_sequence
`transformer/pretrain_dataset.h` | 685 | 11062 | `198188106caf` | 46:lang_from_dirname, 80:lang_sample_weight
`transformer/safetensors.h` | 732 | 9518 | `1a8fbee14c96` | 54:dtype_bytes, 65:dtype_str, 76:dtype_from_str, 88:bf16_to_f32, 95:f32_to_bf16, 109:bf16_to_f32_array, 115:f32_to_f16, 154:f16_to_f32, 173:f16_to_f32_array, 179:f32_to_bf16_array, 220:json_string, 231:shape_to_json
`transformer/train_cuda.cu` | 3685 | 69532 | `c6de2bb232f8` | 78:sync_arch, 131:infer_bin_is_python, 147:clkt_mix64, 156:grad_ckpt_mode_name, 177:safety_mode_name, 234:signal_handler, 237:shell_quote, 248:budget_progress, 253:write_pending_gate_file, 278:clear_pending_gate_file, 288:gate_file_passed_for_gen, 309:run_clkt_eval, 414:detect_num_gpus_pre_fork, 453:make_upload_snapshot, 477:get_rss_mb, 493:fmt_tok, 503:fmt_tok2, 511:fmt_tok_short, 520:fmt_dur, 538:fmt_bar, 555:parse_token_count, 577:compute_phases, 744:get_phase_for_tokens, 753:get_seq_len_for_tokens, 758:get_phase_idx_for_tokens, 772:wsd_lr_tokens, 817:cosine_lr_tokens, 830:save_checkpoint, 841:run_eval, 1043:save_checkpoint, 1290:init_params, 1348:should_checkpoint, 1353:main
`transformer/train_cuda_unified.cu` | 2448 | 42518 | `ec195b09f40f` | 72:sync_arch, 120:shell_quote, 130:make_stage_upload_snapshot, 160:sig_handler, 177:load_model, 240:append_utf8_codepoint, 258:parse_hex4, 273:json_parse_string_at, 322:json_skip_ws, 326:json_skip_value, 373:parse_json_top_level_strings, 404:get_field_str, 419:build_assistant_mask, 441:load_sft_data, 517:load_dpo_data, 596:load_rl_data, 663:gather_logits_rows_kernel, 686:launch_gather_logits_rows, 697:sample_top_k_host, 809:init_posttrain_arena, 821:alloc_grads, 844:gather_grads, 858:optimizer_step_fused, 865:ddp_allreduce, 879:train_step_ce, 951:ddp_world, 958:ddp_rank, 965:sched_lr, 982:main
`transformer/train_step.cuh` | 655 | 13844 | `3f616a5c2dbd` | 33:check_fwd_nan, 89:layer_base, 90:final_rms_index, 117:view_as, 128:linear_matmul_into, 142:linear_matmul_pair_into, 160:linear_matmul_triple_into, 186:run_layer_body_forward, 282:forward, 439:build_param_grad_table, 470:run_layer_backward, 580:backward
`transformer/transformer.cpp` | 419 | 6410 | `321dd1e6f49e` | 14:Transformer::Transformer, 30:Transformer::matmul_vec, 58:Transformer::rms_norm, 71:Transformer::precompute_rope, 101:Transformer::apply_rope, 125:Transformer::swiglu, 139:Transformer::load_safetensors, 251:Transformer::reset_kv_cache, 263:Transformer::forward_one_token
`transformer/transformer.h` | 98 | 1290 | `3f9eaea12b9e` | —

## viz

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`viz/01_bpe.html` | 42 | — | `81f96d5708ff` | —
`viz/02_embedding.html` | 41 | — | `04d3bd45fc06` | —
`viz/03_rmsnorm.html` | 33 | — | `02191c04a2b2` | —
`viz/04_qkv.html` | 62 | — | `00b0f6c79609` | —
`viz/05_rope.html` | 49 | — | `a16303b27e7b` | —
`viz/06_attention.html` | 81 | — | `d5af390a2221` | —
`viz/07_projection.html` | 45 | — | `06c554d59faa` | —
`viz/08_rmsnorm2.html` | 29 | — | `1375a6a70665` | —
`viz/09_swiglu.html` | 69 | — | `8997cb504b9e` | —
`viz/10_loss.html` | 56 | — | `e798fadf6e9f` | —
`viz/11_backprop.html` | 71 | — | `bbabd38d9661` | —
`viz/12_adamw.html` | 76 | — | `0ca480a398cc` | —
`viz/13_schedule.html` | 104 | — | `434ac7394459` | —
`viz/14_curriculum.html` | 87 | — | `aeeaad36dfda` | —
`viz/15_infra.html` | 137 | — | `e5b6c6fe522d` | —
`viz/animator.html` | 67 | — | `8d02f96605a4` | —
`viz/animator.js` | 335 | 10644 | `dc6c5d0a0914` | —
`viz/index.html` | 81 | — | `45aaf46e796e` | —
`viz/shared.css` | 76 | — | `121049404afe` | —
`viz/shared.js` | 426 | 11640 | `725dc29d062e` | —

## vocab_10

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`vocab_10/merges.txt` | 98033 | — | `d2464d021f0c` | —
`vocab_10/vocab.txt` | 98304 | — | `38642a8f472b` | —

## wrapper

Path | Lines | v10 | Hash | Definitions or format
---|---:|---:|---|---
`wrapper/experiment/README.md` | 35 | — | `2997c0ec8b94` | —
`wrapper/experiment/attention/probe.c` | 27 | 765 | `ae1de7bfd656` | 10:io, 11:main
`wrapper/experiment/attention/run.py` | 121 | 2213 | `cf9a95b76f73` | 31:oracle, 49:run, 79:compare, 88:main
`wrapper/experiment/attention/worker.py` | 50 | 873 | `38fd7772f98d` | 5:warp_dot, 12:attention
`wrapper/experiment/cpu.c` | 153 | 3752 | `623e510f27df` | 11:require, 15:check_range, 22:cudaMalloc, 29:cudaFree, 34:cudaMemcpy, 40:cudaMemset, 41:cudaMallocAsync, 42:cudaFreeAsync, 43:cudaMemsetAsync, 44:cudaDeviceSynchronize, 45:cudaGetDeviceCount, 46:cudaSetDevice, 60:__cudaRegisterFatBinaryEnd, 61:__cudaUnregisterFatBinary, 62:__cudaRegisterFunction, 68:__cudaPushCallConfiguration, 71:__cudaPopCallConfiguration, 77:dim, 81:rms, 105:cudaLaunchKernel
`wrapper/experiment/exports.map` | 4 | — | `51c7c53507c5` | —
`wrapper/experiment/gemm/abi.h` | 6 | 109 | `4b5ef88cd1bb` | 3:cublasGemmEx
`wrapper/experiment/gemm/probe.c` | 34 | 862 | `c77cf1c0cc5f` | 10:sample, 11:test, 29:main
`wrapper/experiment/gemm/run.py` | 72 | 1122 | `4b994bc81db8` | 26:run
`wrapper/experiment/gemm/shim.c` | 23 | 519 | `70b74726eefc` | 7:fail, 8:pipe_io, 12:cublasGemmEx
`wrapper/experiment/mlx_bridge.h` | 35 | 1015 | `0569eb1dc148` | 4:transfer, 8:mlx_launch
`wrapper/experiment/parity/README.md` | 16 | — | `badd58834bb2` | —
`wrapper/experiment/parity/ce_embed.py` | 110 | 2643 | `e09a8633fb17` | 20:inputs, 31:mlx_run, 47:cuda_run, 69:digest, 72:compare, 88:input_hash
`wrapper/experiment/parity/compare_paired.py` | 30 | 667 | `f67103903f79` | 10:diff, 21:compare
`wrapper/experiment/parity/m3pro-ce-embed.npz` | binary | — | `4b1a87ad5083` | —
`wrapper/experiment/parity/paired.py` | 73 | 2180 | `a247c45df8ad` | 15:slice_tensor, 21:prepare, 31:mlx, 44:cuda
`wrapper/experiment/parity/rms_evidence.py` | 56 | 891 | `83df69c51f8c` | 17:main
`wrapper/experiment/run.sh` | 22 | 538 | `a8c541186e6e` | —
`wrapper/experiment/run_mlx.py` | 130 | 2081 | `0d34845fcf67` | 32:dispatch, 88:run
