// SPDX-License-Identifier: Apache-2.0
// Runtime logits use one anonymous disk file (1 MiB per row), regardless of oracle count.
#include "kld_long.h"
#include "kld_heldout.h"
#include "../../engine/gfx1151/runtime_memory_policy.h"
#include "../../engine/model/nemochonk/forward.h"
#include <fcntl.h>
#include <bit>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <unistd.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace {
using namespace crucible::nemochonk;
using namespace nano_kld;
static_assert(kVocab==262144 && kernels::kDsaTopK==kBoundary);
static_assert(kReplayRows<=gpu::kMaxVerify && kReplayRows<=Workspace::kLogitRows);
static_assert(sizeof(int)==4 && std::endian::native==std::endian::little);

struct Corpus {
  std::string name;
  std::vector<int> ids;
};
struct Options {
  std::string checkpoint, output, scratch=".";
  std::vector<Corpus> corpora;
  bool dual=false;
  double limit=INFINITY;
  int capacity=0;
};

Corpus Load(const std::string& spec) {
  const auto sep=spec.find(':');
  Require(sep!=std::string::npos && sep>0 && sep+1<spec.size(),"expected NAME:PATH");
  Corpus c{spec.substr(0,sep),{}};
  Require(c.name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")
          ==std::string::npos,"invalid corpus name");
  const auto path=spec.substr(sep+1);
  std::ifstream in(path,std::ios::binary);
  Require(in.good(),"cannot open corpus");
  if (path.ends_with(".i32") || path.ends_with(".bin")) {
    in.seekg(0,std::ios::end);
    const std::streamoff bytes=in.tellg();
    Require(bytes>0 && bytes%4==0 && bytes/4<=kNemoContext,"invalid i32 length");
    c.ids.resize(bytes/4);
    in.seekg(0);
    Require(bool(in.read(reinterpret_cast<char*>(c.ids.data()),bytes)),"short i32 read");
  } else {
    for (std::string word;in>>word;) {
      int id;
      auto end=word.data()+word.size();
      auto [ptr,err]=std::from_chars(word.data(),end,id);
      Require(err==std::errc{} && ptr==end && c.ids.size()<kNemoContext,"invalid text ID or length");
      c.ids.push_back(id);
    }
    Require(in.eof() && !in.bad(),"text read error");
  }
  Require(c.ids.size()>kBoundary+1,"need at least 2050 tokens to cross DSA Top-2048");
  for (int id:c.ids) Require(id>=0 && id<kVocab,"token ID outside Tekken vocabulary");
  return c;
}

Options Parse(int argc, char** argv) {
  Require(argc>=3 && !std::string_view(argv[1]).starts_with("--"),
          "usage: nemochonk_kld_long_gpu CHECKPOINT (--corpus NAME:PATH ... | --self-test) "
          "[--dual-oracle|--vs-bf16] [--max-kl N] [--json-out FILE] [--scratch-dir DIR]");
  Options o;
  o.checkpoint=argv[1];
  bool fixture=false;
  for (int i=2;i<argc;++i) {
    const std::string arg=argv[i];
    if (arg=="--self-test") fixture=true;
    else if (arg=="--dual-oracle" || arg=="--vs-bf16") o.dual=true;
    else {
      Require(++i<argc && *argv[i],"missing option value");
      const std::string s=argv[i];
      if (arg=="--corpus") o.corpora.push_back(Load(s));
      else if (arg=="--json-out") o.output=s;
      else if (arg=="--scratch-dir") o.scratch=s;
      else if (arg=="--max-kl") {
        size_t used;
        o.limit=std::stod(s,&used);
        Require(used==s.size() && std::isfinite(o.limit) && o.limit>=0,"invalid KL threshold");
      } else throw std::runtime_error("unknown option: "+arg);
    }
  }
  Require(fixture==o.corpora.empty(),"select either --self-test or one or more corpora");
  if (fixture) {
    auto& ids=o.corpora.emplace_back(Corpus{"self_test",{}}).ids;
    for (int i=0;i<kBoundary+9;++i) ids.push_back(heldout::code[i%std::size(heldout::code)]);
  }
  for (const auto& c:o.corpora) {
    Require(std::count_if(o.corpora.begin(),o.corpora.end(),[&](auto& x){return x.name==c.name;})==1,
            "duplicate corpus name");
    o.capacity=std::max(o.capacity,int(c.ids.size()));
  }
  return o;
}

void Mode(bool exact) {
  Require(setenv("CRUCIBLE_EXACT",exact ? "1" : "0",1)==0 && crucible::NumericsExact()==exact,"mode error");
}

void Runtime(const Options& o, FILE* file) {
  Mode(false);
  Network net(o.checkpoint,o.capacity);
  for (const auto& c:o.corpora) {
    Replay(net,c.ids,[&](int,int,std::span<const float> logits) {
      Require(logits.size()==kVocab && fwrite(logits.data(),sizeof(float),kVocab,file)==kVocab,
              "cannot save runtime logits; check scratch space");
    });
  }
  Require(fflush(file)==0,"cannot flush runtime logits");
}

bool Oracle(const Options& o, FILE* file, bool raw, std::ostream& out) {
  Mode(true);
  Require(fseek(file,0,SEEK_SET)==0,"cannot rewind runtime logits");
  Network net(o.checkpoint,o.capacity,false,{},{},raw);
  std::vector<float> runtime(kVocab);
  bool pass=true;
  for (const auto& c:o.corpora) {
    Scores scores;
    Replay(net,c.ids,[&](int pos,int target,std::span<const float> ref) {
      Require(ref.size()==kVocab && fread(runtime.data(),sizeof(float),kVocab,file)==kVocab,
              "short logit row");
      scores.Add(pos,Compare(ref,runtime,target));
    });
    const bool ok=scores.Pass(o.limit);
    if (raw || &c!=&o.corpora.front()) out << ',';
    out << "{\"corpus\":\"" << c.name << "\",\"oracle\":\"" << (raw ? "bf16" : "mxfp8")
        << "\",\"pass\":" << ok << ',';
    scores.Write(out);
    out << '}';
    pass &= ok;
  }
  return pass;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const auto o=Parse(argc,argv);
    // This branch has the built-in runtime pack. Do not label it as a sidecar run.
    const char* sidecar=std::getenv("CRUCIBLE_NEMO_TRUNK");
    Require(!sidecar || !*sidecar,"this build evaluates the built-in Nano runtime; unset CRUCIBLE_NEMO_TRUNK");
    struct OutputGuard {
      std::string path;
      FILE* fp = nullptr;
      bool committed = false;
      ~OutputGuard() {
        if (fp) fclose(fp);
        if (!committed && !path.empty()) std::remove(path.c_str());
      }
    } json_out;
    if (!o.output.empty()) {
      json_out.fp=fopen(o.output.c_str(),"wx");
      Require(json_out.fp!=nullptr,"choose a new JSON output path");
      json_out.path=o.output;
    }
    Require(crucible::SetRuntimeMemoryDefaults(),"cannot configure HIP memory defaults");
    const int fd=open(o.scratch.c_str(),O_TMPFILE|O_RDWR|O_CLOEXEC,0600);
    Require(fd>=0,"use --scratch-dir with a writable filesystem that supports O_TMPFILE");
    std::unique_ptr<FILE,decltype(&fclose)> file(fdopen(fd,"w+b"),fclose);
    if (!file) { close(fd); throw std::runtime_error("cannot open logit stream"); }
    Runtime(o,file.get());
    std::ostringstream out;
    out << std::setprecision(17) << std::boolalpha << "{\"vocab\":" << kVocab
        << ",\"chunk_rows\":" << kReplayRows << ",\"max_kl\":";
    if (std::isfinite(o.limit)) out << o.limit;
    else out << "null";
    out << ",\"results\":[";
    bool pass=Oracle(o,file.get(),false,out);
    if (o.dual) pass &= Oracle(o,file.get(),true,out);
    out << "],\"pass\":" << pass << "}\n";
    std::cout << out.str();
    if (json_out.fp) {
      const bool written=fputs(out.str().c_str(),json_out.fp)>=0;
      FILE* fp=json_out.fp;
      json_out.fp=nullptr;
      Require(fclose(fp)==0 && written,"cannot write JSON receipt");
      json_out.committed=true;
    }
    return pass ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "Long KLD: " << e.what() << '\n';
    return 2;
  }
}
