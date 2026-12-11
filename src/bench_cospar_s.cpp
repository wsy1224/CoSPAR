#include "cospar_s.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace {

double compute_median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const size_t m = v.size() / 2;
  return (v.size() & 1) ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

double compute_cv(const std::vector<double>& v) {
  if (v.size() < 2) return 0.0;
  double mean = 0.0;
  for (double x : v) mean += x;
  mean /= static_cast<double>(v.size());
  if (mean <= 0.0) return 0.0;
  double sq = 0.0;
  for (double x : v) sq += (x - mean) * (x - mean);
  return std::sqrt(sq / static_cast<double>(v.size())) / mean;
}

struct CliArgs {
  std::vector<std::string> presets;
  int keys = 3;
  int warmups = 1;
  int batches = 2;
  int chain_rounds = 2;
  int panel_override = 0;
  int window_override = 0;
  bool validate = false;
  std::string json_out;
};

CliArgs parse_cli(int argc, char** argv) {
  CliArgs a;
  bool explicit_keys = false, explicit_batches = false;
  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    if (s == "--validate") {
      a.validate = true;
    } else if (s == "--all-main") {
      for (auto* p : {"main_bin_4", "main_bin_6", "main_bin_8",
                      "main_ter_4", "main_ter_6", "main_ter_8"}) {
        a.presets.emplace_back(p);
      }
    } else if (s == "--all-compact") {
      for (auto* p : {"compact_bin_4", "compact_bin_6", "compact_bin_8"}) {
        a.presets.emplace_back(p);
      }
    } else if (s == "--all-arb") {
      for (auto* p : {"arb_bin_4", "arb_bin_6", "arb_bin_8",
                      "arb_ter_4", "arb_ter_6", "arb_ter_8"}) {
        a.presets.emplace_back(p);
      }
    } else if (s == "--preset" && i + 1 < argc) {
      a.presets.emplace_back(argv[++i]);
    } else if (s == "--keys" && i + 1 < argc) {
      a.keys = std::stoi(argv[++i]);
      explicit_keys = true;
    } else if (s == "--warmups" && i + 1 < argc) {
      a.warmups = std::stoi(argv[++i]);
    } else if (s == "--batches" && i + 1 < argc) {
      a.batches = std::stoi(argv[++i]);
      explicit_batches = true;
    } else if (s == "--chain-rounds" && i + 1 < argc) {
      a.chain_rounds = std::stoi(argv[++i]);
    } else if (s == "--panel" && i + 1 < argc) {
      a.panel_override = std::stoi(argv[++i]);
    } else if (s == "--window" && i + 1 < argc) {
      a.window_override = std::stoi(argv[++i]);
    } else if (s == "--json-out" && i + 1 < argc) {
      a.json_out = argv[++i];
    } else if (s == "--help") {
      std::cout << "Usage: bench_cospar_s [--preset ID | --all-main | --all-compact | --all-arb]\n"
                << "                      [--keys K] [--warmups W] [--batches B] [--panel P]\n"
                << "                      [--window M] [--validate] [--chain-rounds C]\n"
                << "                      [--json-out FILE]\n";
      std::exit(0);
    } else {
      throw std::invalid_argument("unknown or incomplete flag: " + s);
    }
  }
  if (a.presets.empty()) a.presets.emplace_back("main_bin_6");
  if (a.validate) {
    if (!explicit_keys) a.keys = 3;
    if (!explicit_batches) a.batches = 1;
  }
  return a;
}

std::string run_preset(const cospar::CoSPARSConfig& cfg, const CliArgs& cli) {
  cospar::CsPrng rng(false);
  const int alphabet = 1 << cfg.precision;
  const double input_sigma = std::exp2(cfg.input_sigma_bits);

  std::vector<uint64_t> lut(alphabet);
  for (int x = 0; x < alphabet; ++x) lut[x] = (3 * x + 1) & (alphabet - 1);

  TRLWE tv = trlwe_alloc_new_sample(1, cfg.N);
  cospar::build_test_vector(tv, lut, cfg.precision);
  TRLWE ct_in = trlwe_alloc_new_sample(1, cfg.n);
  TRLWE ct_out = trlwe_alloc_new_sample(1, cfg.n);

  std::vector<double> key_total_ms, key_init_ms, key_br_ms, key_pack_ms, key_ks_ms;
  cospar::EndpointStats pooled_stats;
  long double worst_key_dfr = -std::numeric_limits<long double>::infinity();
  uint64_t brk_bytes = 0, total_key_bytes = 0;
  size_t horner_steps = 0;

  for (int k = 0; k < cli.keys; ++k) {
    cospar::CoSPARSEvaluator ev(cfg, rng);
    brk_bytes = ev.brk_payload_bytes();
    total_key_bytes = ev.total_key_payload_bytes();
    horner_steps = ev.num_horner_steps();

    if (cli.validate) {
      cospar::EndpointStats key_stats;
      for (int b = 0; b < cli.batches; ++b) {
        std::vector<uint64_t> msgs(cfg.n), expected(cfg.n);
        for (int i = 0; i < cfg.n; ++i) {
          msgs[i] = rng.uniform_u32(alphabet);
          expected[i] = lut[msgs[i]];
        }
        cospar::encrypt_exact_rlwe(ct_in, msgs, ev.outer_secret(), cfg.precision, input_sigma, rng);
        const int rounds = (b == 0) ? std::max(1, cli.chain_rounds) : 1;
        for (int r = 0; r < rounds; ++r) {
          cospar::CoSPARSTimings dummy_t;
          ev.bootstrap_batch(ct_out, ct_in, tv, dummy_t);
          key_stats.observe_rlwe_output(ct_out, ev.outer_secret(), expected, cfg.N, cfg.precision);
          if (r + 1 < rounds) {
            trlwe_copy(ct_in, ct_out);
            for (int i = 0; i < cfg.n; ++i) expected[i] = lut[expected[i]];
          }
        }
      }
      worst_key_dfr = std::max(worst_key_dfr, key_stats.log2_dfr(cfg.N, cfg.precision));
      pooled_stats.merge(key_stats);
    } else {
      std::vector<uint64_t> msgs(cfg.n), expected(cfg.n);
      for (int w = 0; w < cli.warmups; ++w) {
        for (int i = 0; i < cfg.n; ++i) msgs[i] = rng.uniform_u32(alphabet);
        cospar::encrypt_exact_rlwe(ct_in, msgs, ev.outer_secret(), cfg.precision, input_sigma, rng);
        cospar::CoSPARSTimings wt;
        ev.bootstrap_batch(ct_out, ct_in, tv, wt);
      }

      std::vector<double> b_tot, b_init, b_br, b_pack, b_ks;
      for (int b = 0; b < cli.batches; ++b) {
        for (int i = 0; i < cfg.n; ++i) {
          msgs[i] = rng.uniform_u32(alphabet);
          expected[i] = lut[msgs[i]];
        }
        cospar::encrypt_exact_rlwe(ct_in, msgs, ev.outer_secret(), cfg.precision, input_sigma, rng);
        cospar::CoSPARSTimings bt;
        ev.bootstrap_batch(ct_out, ct_in, tv, bt);
        b_tot.push_back(bt.total_ms());
        b_init.push_back(bt.init_ms);
        b_br.push_back(bt.br_ms);
        b_pack.push_back(bt.pack_ms);
        b_ks.push_back(bt.ks_ms);
      }
      pooled_stats.observe_rlwe_output(ct_out, ev.outer_secret(), expected, cfg.N, cfg.precision);
      if (pooled_stats.decode_failures != 0 || pooled_stats.next_ms_failures != 0) {
        throw std::runtime_error("post-timing verification failed on preset " + cfg.name);
      }
      key_total_ms.push_back(compute_median(b_tot));
      key_init_ms.push_back(compute_median(b_init));
      key_br_ms.push_back(compute_median(b_br));
      key_pack_ms.push_back(compute_median(b_pack));
      key_ks_ms.push_back(compute_median(b_ks));
    }
  }

  free_trlwe(ct_out);
  free_trlwe(ct_in);
  free_trlwe(tv);

  if (cli.validate && (pooled_stats.decode_failures != 0 || pooled_stats.next_ms_failures != 0)) {
    throw std::runtime_error("validation observed decryption or next-MS failure on " + cfg.name);
  }

  std::ostringstream js;
  js << std::fixed << std::setprecision(6);
  js << "    {\n"
     << "      \"preset\": \"" << cfg.name << "\",\n"
     << "      \"method\": \"CoSPAR-S\",\n"
     << "      \"mode\": \"" << (cli.validate ? "validate" : "benchmark") << "\",\n"
     << "      \"precision_bits\": " << cfg.precision << ",\n"
     << "      \"secret_family\": \"" << (cfg.ternary ? "ternary" : "binary") << "\",\n"
     << "      \"bounded_gap\": " << (cfg.bounded_gap ? "true" : "false") << ",\n"
     << "      \"n\": " << cfg.n << ",\n"
     << "      \"N\": " << cfg.N << ",\n"
     << "      \"h\": " << cfg.h << ",\n"
     << "      \"K\": " << horner_steps << ",\n"
     << "      \"window_M\": " << cfg.window_M << ",\n"
     << "      \"panel_P\": " << cfg.panel_P << ",\n"
     << "      \"keys\": " << cli.keys << ",\n"
     << "      \"brk_mib\": " << cospar::mib_from_bytes(brk_bytes) << ",\n"
     << "      \"total_key_mib\": " << cospar::mib_from_bytes(total_key_bytes) << ",\n";

  if (!cli.validate) {
    const double med_batch = compute_median(key_total_ms);
    const double med_init = compute_median(key_init_ms);
    const double med_br = compute_median(key_br_ms);
    const double med_pack = compute_median(key_pack_ms);
    const double med_ks = compute_median(key_ks_ms);
    const auto [mn, mx] = std::minmax_element(key_total_ms.begin(), key_total_ms.end());
    js << "      \"batch_median_ms\": " << med_batch << ",\n"
       << "      \"amortized_ms_per_output\": " << (med_batch / cfg.n) << ",\n"
       << "      \"init_ms_per_output\": " << (med_init / cfg.n) << ",\n"
       << "      \"br_ms_per_output\": " << ((med_init + med_br) / cfg.n) << ",\n"
       << "      \"pack_ms_per_output\": " << (med_pack / cfg.n) << ",\n"
       << "      \"ks_ms_per_output\": " << (med_ks / cfg.n) << ",\n"
       << "      \"min_ms_per_output\": " << (*mn / cfg.n) << ",\n"
       << "      \"max_ms_per_output\": " << (*mx / cfg.n) << ",\n"
       << "      \"cv\": " << compute_cv(key_total_ms) << ",\n"
       << "      \"sanity_errors\": 0\n";
    std::cout << std::fixed << "[CoSPAR-S] " << std::left << std::setw(15) << cfg.name
              << " | amor=" << std::setprecision(4) << (med_batch / cfg.n) << " ms"
              << " (BR=" << ((med_init + med_br) / cfg.n)
              << ", Pack=" << (med_pack / cfg.n)
              << ", KS=" << (med_ks / cfg.n) << ")"
              << " | BRK=" << std::setprecision(1) << cospar::mib_from_bytes(brk_bytes)
              << " MiB, Total=" << cospar::mib_from_bytes(total_key_bytes) << " MiB\n";
  } else {
    js << "      \"checked_outputs\": " << pooled_stats.samples << ",\n"
       << "      \"decode_failures\": " << pooled_stats.decode_failures << ",\n"
       << "      \"next_ms_failures\": " << pooled_stats.next_ms_failures << ",\n"
       << "      \"next_ms_mean_q\": " << static_cast<double>(pooled_stats.mean()) << ",\n"
       << "      \"next_ms_rms_q\": " << static_cast<double>(pooled_stats.rms()) << ",\n"
       << "      \"next_ms_max_abs_q\": " << static_cast<double>(pooled_stats.max_abs) << ",\n"
       << "      \"pooled_log2_dfr\": "
       << static_cast<double>(pooled_stats.log2_dfr(cfg.N, cfg.precision)) << ",\n"
       << "      \"worst_key_log2_dfr\": " << static_cast<double>(worst_key_dfr) << "\n";
    std::cout << "[CoSPAR-S][validate] " << std::left << std::setw(15) << cfg.name
              << " | samples=" << pooled_stats.samples
              << " | errors=" << (pooled_stats.decode_failures + pooled_stats.next_ms_failures)
              << " | RMS=" << std::setprecision(4) << static_cast<double>(pooled_stats.rms())
              << " | pooled_DFR=2^" << std::setprecision(2)
              << static_cast<double>(pooled_stats.log2_dfr(cfg.N, cfg.precision))
              << " | worst_key_DFR=2^" << static_cast<double>(worst_key_dfr) << "\n";
  }
  js << "    }";
  return js.str();
}

}  // namespace

int main(int argc, char** argv) {
  std::cout << std::unitbuf;
  try {
    const CliArgs cli = parse_cli(argc, argv);
    std::vector<std::string> entries;
    for (const auto& name : cli.presets) {
      auto cfg = cospar::CoSPARSConfig::preset(name);
      if (cli.panel_override > 0) cfg.panel_P = cli.panel_override;
      if (cli.window_override > 0) cfg.window_M = cli.window_override;
      entries.push_back(run_preset(cfg, cli));
    }

    std::ostringstream doc;
    doc << "{\n  \"suite\": \"CoSPAR-S\",\n  \"results\": [\n";
    for (size_t i = 0; i < entries.size(); ++i) {
      doc << entries[i] << (i + 1 < entries.size() ? ",\n" : "\n");
    }
    doc << "  ]\n}\n";

    if (!cli.json_out.empty()) {
      std::ofstream out(cli.json_out);
      if (!out) throw std::runtime_error("failed to open json output: " + cli.json_out);
      out << doc.str();
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "bench_cospar_s error: " << e.what() << "\n";
    return 1;
  }
}
