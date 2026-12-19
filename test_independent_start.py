"""Cold-start contract for the independent Blue/Gold experiment. CPU only."""
import ast
import json
from pathlib import Path
import subprocess
import sys

def test_independent_feedback_pair(tmp_path):
    import family_pilot as pilot
    from policy_audit import audit_command

    copies = []
    commands = []
    for arm in ("off", "on"):
        root = tmp_path / arm
        root.mkdir()
        copies.append(pilot.prepare(root))
        cmd = pilot.command(root, arm == "on", replicate=20, experiment="feedback",
                            micro=512, updates=4)
        assert not audit_command(cmd)
        assert not set(cmd).intersection({"--init-model", "--resume"})
        assert not list(root.rglob("*.pt"))
        env = json.loads(cmd[cmd.index("--env-json") + 1])
        assert env["preview"] and env["observe_last_tarot_planet"]
        assert env["auto_order"] is env["auto_card_order"] is False
        for path in (root / "code").glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf8"))
            imports = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
            imports += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
            assert not any(name.lower().startswith(("walter", "jackdaw")) for name in imports)
        commands.append(cmd[cmd.index("--device"):])
    assert copies[0] == copies[1]
    assert [(a, b) for a, b in zip(*commands, strict=True) if a != b] == [("0.0", "0.1")]
    assert pilot.BASE == 0
    # Isolate imports from the project, user site, PYTHONPATH and other tests.
    subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                    str(tmp_path / "off" / "code"), str(pilot.ENGINE / "python"),
                    json.dumps(env)], check=True, timeout=60)


def smoke(code, engine, env):
    sys.path[:0] = [code, engine]
    import balatro_env as be
    import packed
    import p1_learning as p1
    import policy
    import torch
    assert be.POLICY_ONLY_ABI == 1
    assert Path(policy.__file__).resolve().parent == Path(code).resolve()
    torch.set_num_threads(1)
    torch.manual_seed(20)
    model = policy.BalatroPolicy(
        d_model=256, n_layers=4, n_heads=8, d_ff=1024, d_trunk=1024,
        obs_v4=True, obs_r5=True,
        p1_config=p1.P1Config(enabled=True, phase_value=True, staged_gae=True,
                              distributional_value=True, phase_lambdas=(.95, .95, .95)))
    cfg = dict(json.loads(env), deck="blue", stake=8, unlock_mode="full", endless=False)
    vec = be.BalatroVecEnv(2, cfg, threads=1)
    host, arrays = packed.alloc_buffers(2, pin_memory=False)
    vec.bind_buffers(arrays)
    vec.reset_arrays([920001, 920002])
    for _ in range(4):
        obs = packed.obs_dict(host["obs_f"], host["obs_i"])
        masks = packed.mask_dict(host["mask_b"], host["mask_i"])
        out = model.act(obs, masks)
        assert out["valid"].all() and torch.isfinite(out["fpack"]).all()
        vec.step_arrays(*packed.actions_to_arrays(out))
        assert not arrays["fallback"].any()
    assert not any(k.lower().startswith(("walter", "jackdaw")) for k in sys.modules)
    print("CPU cold start OK, 8 policy decisions,", sum(t.numel() for t in model.parameters()), "parameters")


if __name__ == "__main__":
    smoke(*sys.argv[1:])
