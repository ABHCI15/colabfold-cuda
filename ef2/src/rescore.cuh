// Score a list of single-model mmCIFs against one featurised EF2 target.
#pragma once
#if defined(LF_KSHARD) && LF_KSHARD > 0
// A kernel part (af3/src/kshard.h) compiles foldInput for the kernels it names and never runs it. The readers below are
// 40% of what such a part costs before its first kernel, so it gets names to compile against, its own to this file.
#include <string>
#include <vector>
namespace rescore { namespace {
struct Pose { std::string path; std::vector<float> xyz; };
struct Output {
  std::string stem;
  explicit Output(const std::string&) {}
  std::string pose(int) const { return {}; }
  void add(int, const std::string&, double, const Confidence&, bool) {}
  void publish() {}
};
std::vector<Pose> read(const std::string&, const std::string&, const OutputFeatures&, int) { return {}; }
} }  // namespace rescore
#else
#include "../../cpp/featurise/ccd.h"
#include "../../cpp/featurise/input_files.h"
#include <tuple>
#include <iomanip>
#include <climits>
#include <string_view>
#include <filesystem>
#include <unistd.h>

namespace rescore {
inline bool validRequest(int argc, char** argv) {
  int lists = 0, targets = 0;
  std::string_view conflict;
  for (int i = 1; i < argc; ++i) {
    const std::string_view a(argv[i]);
    auto flag = a.substr(0, a.find('='));
    if (flag == "--score-structures") { ++lists; if (a.size() <= 19) conflict = flag; }
    else if (flag == "--job" || flag == "--sequence") {
      ++targets;
      if (flag == "--job" && lf::upper(std::string(a.substr(a.size() - 5))) != ".JSON") conflict = flag;
    } else if (flag == "--samples" || flag == "--batch" || flag == "--serve" || flag == "--server" ||
               flag == "--prepared" || flag == "--frames" || flag == "--warm" || flag == "--oracle" ||
               flag == "--steps" || flag == "--schedule" || flag == "--update" || flag == "--no-churn" ||
               flag == "--load-pair-embedding" || flag == "--no-confidence" || a == "--confidence=none" ||
               flag == "--embeddings-only" || flag == "--save-embeddings" ||
               flag == "--save-plm-embeddings" || flag == "--save-distogram" || flag == "--distogram-logits" ||
               (flag == "--gpus" && a != "--gpus=1") || (flag == "--out" && (a.size() <= 6 || a == "--out=/dev/null" || a.back() == '/'))) conflict = flag;
  }
  if (!lists || (lists == 1 && targets == 1 && conflict.empty() && !strncmp(argv[1], "--", 2))) return true;
  fprintf(stderr, "--score-structures=<list> requires one local sequence or JSON target on one GPU");
  if (!conflict.empty()) fprintf(stderr, " (invalid or incompatible %s)", std::string(conflict).c_str());
  fprintf(stderr, "\n");
  return false;
}

// Reserve one prefix for the whole run, including partial runs.
inline void checkOutput(const std::filesystem::path& stem) {
  const std::string prefix = stem.filename().string();
  for (const auto& entry : std::filesystem::directory_iterator(stem.has_parent_path() ? stem.parent_path() : ".")) {
    const auto& path = entry.path();
    if (path.filename().string().compare(0, prefix.size(), prefix)) continue;
    const auto ext = path.extension();
    if (ext == ".csv" || ext == ".json" || ext == ".npy")
      throw std::runtime_error(path.string() + " exists, use a fresh output prefix for --score-structures");
  }
}

using Key = std::tuple<std::string, int, std::string, std::string, std::string>;
using Slots = std::map<Key, size_t>;
struct Pose { std::string path; std::vector<float> xyz; };

inline std::vector<float> coordinates(const std::string& path, const Slots& slots, int atoms) {
  // CIF data names are case-insensitive. Atom and chain identifiers retain their case.
  const auto text = lf::input::read(path);
  // A second atom table can add different tags to the first even without duplicate columns.
  bool table = false, header = false, inSites = false;
  for (const auto& token : rfd4p::cif::tokenize(text, true)) {
    if (!token.quoted && token.value == "loop_") { header = true; inSites = false; continue; }
    if (token.quoted || token.value.empty() || token.value[0] != '_') { header = false; continue; }
    if (lf::upper(token.value.substr(0, 11)) == "_ATOM_SITE.") {
      if (!header || (table && !inSites)) throw std::runtime_error("expected one _atom_site loop");
      table = inSites = true;
    }
  }
  auto block = lf::input::cif(text);
  auto& sites = block["atom_site"];
  auto col = [&](const std::string& name, bool required = true) -> const std::vector<std::string>& {
    auto& values = sites[name];
    if (values.empty() && !required) return values;
    if (values.size() != slots.size()) throw std::runtime_error("missing or wrong atom count for _atom_site." + name);
    return values;
  };
  const auto& chains = col("label_asym_id");
  const auto& seq = col("auth_seq_id");
  const auto& comp = col("label_comp_id");
  const auto& names = col("label_atom_id");
  const auto& element = col("type_symbol");
  const auto& alt = col("label_alt_id", false);
  const auto& ins = col("pdbx_PDB_ins_code", false);
  const auto& model = col("pdbx_PDB_model_num", false);
  const std::vector<std::string>* xyz[] = {&col("Cartn_x"), &col("Cartn_y"), &col("Cartn_z")};
  std::vector<float> x(3 * size_t(atoms));
  std::vector<bool> seen(atoms);
  for (size_t i = 0; i < slots.size(); ++i) {
    auto present = [i](const auto& v) { return !v.empty() && v[i] != "." && v[i] != "?"; };
    if (present(alt) || present(ins) || (!model.empty() && model[i] != "1"))
      throw std::runtime_error("expected model 1 without alternate locations or insertion codes");
    size_t n;
    int residue = std::stoi(seq[i], &n);
    if (n != seq[i].size()) throw std::runtime_error("invalid auth_seq_id");
    auto it = slots.find({chains[i], residue, comp[i], names[i], lf::upper(element[i])});
    if (it == slots.end() || seen[it->second])
      throw std::runtime_error("unknown or duplicate atom " + chains[i] + "/" + seq[i] + "/" + comp[i] + "/" + names[i]);
    seen[it->second] = true;
    for (int d = 0; d < 3; ++d) {
      float v = std::stof((*xyz[d])[i], &n);
      if (!std::isfinite(v) || n != (*xyz[d])[i].size()) throw std::runtime_error("invalid coordinate");
      x[3 * it->second + d] = v;
    }
  }
  return x;
}

inline std::vector<Pose> read(const std::string& list, const std::string& dir, const OutputFeatures& ft, int A) {
  std::ifstream f(list);
  if (!f) throw std::runtime_error("cannot open " + list);
  Slots slots;
  for (auto& a : structureAtoms(dir, ft)) {
    Key key{a.chain, a.seq, a.comp, a.name, lf::upper(a.element)};
    if (a.icode != ' ' || a.slot >= size_t(A) || !slots.emplace(key, a.slot).second)
      throw std::runtime_error("ambiguous target atom layout");
  }
  if (slots.empty()) throw std::runtime_error("empty target atom layout");
  const auto parent = std::filesystem::path(list).parent_path();
  std::string line;
  std::vector<Pose> poses;
  while (std::getline(f, line)) {
    if (line.find('\0') != std::string::npos) throw std::runtime_error("NUL byte in structure list");
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.find_first_not_of(" \t") == std::string::npos || line[0] == '#') continue;
    const auto& path = line;
    try {
      if (poses.size() == INT_MAX) throw std::runtime_error("too many structures");
      poses.push_back({path, coordinates((parent / path).string(), slots, A)});
    } catch (const std::exception& e) {
      throw std::runtime_error(path + ": " + e.what());
    }
  }
  if (f.bad() || poses.empty()) throw std::runtime_error("empty or unreadable structure list " + list);
  return poses;
}

// Stage the native writer's files beside their destination. All modes publish the first
// summary first, so concurrent writers cannot split ownership. The ranking is last.
struct Output {
  std::filesystem::path dir;
  std::string stem;
  explicit Output(const std::string& out) : stem(confidenceStem(out) + "_pose_") {
    checkOutput(stem);
    std::string tmp = stem + "XXXXXX";
    if (!mkdtemp(tmp.data())) throw std::runtime_error("cannot stage scores for " + out);
    dir = tmp;
  }
  Output(const Output&) = delete;
  Output& operator=(const Output&) = delete;
  ~Output() { std::error_code ec; std::filesystem::remove_all(dir, ec); }

  std::string pose(int k) const { return (dir / std::to_string(k + 1)).string(); }

  std::vector<std::pair<double, std::string>> rows;

  void add(int k, const std::string& path, double score, const Confidence& c, bool chains) {
    if (!std::isfinite(score) || !std::isfinite(c.ptm) || !std::isfinite(c.meanPlddt))
      throw std::runtime_error("nonfinite score for " + path);
    std::ostringstream row;
    row << k + 1 << ',' << std::quoted(path, '"', '"') << ',' << std::setprecision(12) << score << ',' << c.ptm << ',';
    if (chains) row << c.iptm;
    row << ',' << 100 * c.meanPlddt << '\n';
    rows.emplace_back(score, row.str());
  }

  void publish() {
    std::stable_sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    const std::string ranking = "ranking_scores.csv", first = "1_summary_confidences.json";
    const auto path = (dir / ranking).string();
    FILE* csv = openOut(path, "wx");
    fprintf(csv, "rank,pose,structure,ranking_score,ptm,iptm,mean_plddt\n");
    for (size_t i = 0; i < rows.size(); ++i) fprintf(csv, "%zu,%s", i + 1, rows[i].second.c_str());
    closeOut(csv, path);
    auto link = [&](const std::string& name) { std::filesystem::create_hard_link(dir / name, stem + name); };
    link(first);
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
      auto name = entry.path().filename().string();
      if (name != first && name != ranking) link(name);
    }
    link(ranking);
  }
};
}  // namespace rescore
#endif
