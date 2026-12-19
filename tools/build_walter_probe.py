"""Compile a separate offline probe from the pinned worker's existing release libraries."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from . import build_walter_train as train
else:
    import build_walter_train as train


SOURCE=Path(__file__).with_name("walter_probe.rs")
ORDER=SOURCE.with_name("walter_order.rs")
CASES=SOURCE.with_name("walter_order_cases.rs")
OUT=train.pinned.ROOT/"output"/"walter-probe-bin"
EXE=OUT/"probe.exe"


def compose():
    files=train.sources()
    manifest=json.loads((train.BUILD/"build.json").read_bytes())
    if manifest["status"]!="built" or not train.pinned.metadata(files).items()<=manifest.items():
        raise ValueError("need matching built Walter worker")
    text=files[train.pinned.BIN_SRC].decode("utf8")
    for old,new in [
        ("let mut stream = Stream::new(args.collect())?;",
         'if std::env::args().nth(2).as_deref() == Some("order-cases") { return order_cases::run(); }\n'
         '    let mut stream = Stream::new(args.collect())?;'),
        ("let batch = Batch::new(&stream.lanes, Some(&template))?;",
         "let mut scratch: Option<Batch> = None;\n        let batch = Batch::new(&stream.lanes, Some(&template))?;"),
        (".and_then(|req| branch(&stream, &batch, &req));",
         ".and_then(|req| diagnostic(&stream, &batch, &template, &mut scratch, &req));")]:
        if text.count(old)!=1:
            raise ValueError("unexpected worker source")
        text=text.replace(old,new)
    return (text+"\nmod order {\n"+ORDER.read_text(encoding="utf8")+"\n}\n"
            +"mod order_cases {\n"+CASES.read_text(encoding="utf8")+"\n}\n"
            +SOURCE.read_text(encoding="utf8")).encode()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lib=(train.BUILD/"target/release")
    paths=[p for p in lib.rglob("*.rlib") if "-" in p.name and "incremental" not in p.parts]
    src=OUT/"probe.rs"
    code=compose()
    src.write_bytes(code)
    args=["rustc",str(src),"--edition=2024","-C","codegen-units=1","-C","lto=fat","-C","opt-level=1","-A","dead_code"]
    for d in sorted({p.parent for p in paths}):
        args+=["-L","dependency="+str(d)]
    for name,alias in [("jackdaw_core","jackdaw_core"),("jackdaw_env","env_now"),
                       ("jackdaw_data","jackdaw_data"),("serde_json","serde_json")]:
        path,=[p for p in paths if p.name.startswith("lib"+name+"-")]
        args+=["--extern",alias+"="+str(path)]
    check=OUT/"test.exe"
    subprocess.run([*args,"--test","-o",str(check)],check=True,cwd=OUT)
    subprocess.run([str(check),"--test-threads=1"],check=True,cwd=OUT)
    subprocess.run([*args,"-o",str(EXE)],check=True,cwd=OUT)
    (OUT/"manifest.json").write_text(json.dumps(dict(source=sha256(code).hexdigest(),
        exe=sha256(EXE.read_bytes()).hexdigest())),encoding="utf8")


if __name__=="__main__":
    main()
