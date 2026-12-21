import tempfile
import unittest
from pathlib import Path

import policy_audit as audit


class OrderGuardTests(unittest.TestCase):
    def test_public_history_is_opt_in_and_locked_on_resume(self):
        import json
        import night_train
        for observe in (False, True):
            cmd = night_train.command(Path("."), Path("parent"), observe_history=observe)
            env_json = cmd[cmd.index("--env-json")+1]
            env = json.loads(env_json)
            self.assertFalse(audit.audit_command(cmd))
            self.assertEqual("observe_last_tarot_planet" in env, observe)
            cfg = dict(p1_action_family=True, env_json=env_json)
            audit.require_same_experiment(cfg, True, False, None, observe)
            with self.assertRaises(ValueError):
                audit.require_same_experiment(cfg, True, False, None, not observe)
            self.assertTrue(audit.audit_env(dict(env, observe_last_tarot_planet="false")))
            self.assertTrue(audit.audit_env(dict(env, observe_last_tarot_planet=True, obs_version=4)))
        with self.assertRaises(ValueError):
            night_train.command(Path("."), Path("parent"), night=False, observe_history=True)

    def test_family_ablation_is_independent_of_branching(self):
        import night_train as night
        baseline = night.command(Path("."), "parent")
        trial = night.command(Path("."), "parent", action_family=False)
        self.assertEqual(trial, [x for x in baseline if x != "--p1-action-family"])
        self.assertIn("--p1-phase-value", trial)
        self.assertIn("--p1-distributional-value", trial)
        self.assertNotIn("--self-branch-weight", trial)
        with self.assertRaises(ValueError):
            night.command(Path("."), "parent", night=False, action_family=False)

    def test_resume_cannot_change_experiment_midway(self):
        cfg = dict(p1_action_family=True)
        audit.require_same_experiment(cfg, True, False, None)
        for opts in [(False,False,None),(True,True,None),(True,False,.1)]:
            with self.assertRaises(ValueError):
                audit.require_same_experiment(cfg, *opts)
        audit.require_same_experiment(dict(p1_action_family=False, p1_zero_time_moves=True,
                                           self_branch_weight=0.), False, True, 0.)

    def test_night_excludes_action_labels_and_preferences(self):
        import night_train as night
        import json
        base = dict(env_json=night.ENV)
        for key in ("teacher", "teacher_v2", "coach", "demo", "expert_bc"):
            self.assertTrue(audit.audit_config(dict(base, **{key: True})))
            self.assertTrue(audit.audit_command(night.command(Path("."), "ck") +
                                                ["--" + key.replace("_","-")]))
        for key in ("reward_type_play", "build_goal_switch"):
            self.assertTrue(audit.audit_env(dict(night.ENV, **{key: {"pair": 1}})))
        for key in ("voucher_temperature", "blind_temperature"):
            self.assertTrue(audit.audit_config(dict(base, **{key: 2.5})))
        self.assertFalse(audit.audit_config(dict(base, teacher=False, self_branch_weight=.1)))
        self.assertFalse(audit.audit_config(dict(base, env_json=json.dumps(night.ENV))))

    def test_night_defaults_to_zero_and_archived_parent_is_not_an_exception(self):
        import night_train as night
        cmd = night.command(Path("."))
        self.assertNotIn("--resume", cmd)
        self.assertNotIn("--init-model", cmd)
        self.assertNotIn(str(night.ARCHIVE_SOURCE), cmd)
        if night.ARCHIVE_SOURCE.is_file():
            import torch
            archived = torch.load(night.ARCHIVE_SOURCE, map_location="meta", mmap=True,
                                  weights_only=True)
            with self.assertRaises(ValueError):
                audit.require_night_parent(archived)
        cfg = dict(env_json=night.ENV, same_luck=False, p1_enabled=True,
                   pv_prior=0, pv_prior_discard=0, pv_prior_anneal=0,
                   policy_only_abi=night.POLICY_ONLY_ABI, init_model="", resume="")
        ck = dict(config=cfg, model={"learned": 1}, optim={"state": {}})
        audit.require_night_parent(ck)
        for key, value in (("same_luck", True), ("coach", True), ("teacher", True),
                           ("pv_prior_discard", 1), ("policy_only_abi", 0), ("eval_guard_moves", 2)):
            bad = dict(ck, config=dict(cfg, **{key: value}))
            with self.assertRaises(ValueError):
                audit.require_night_parent(bad)

    def test_resume_is_confined_to_the_original_policy_only_run(self):
        import json
        import night_train as night
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            latest = root/"checkpoints/latest.pt"
            latest.parent.mkdir()
            self.assertIsNone(night.local_checkpoint(root))
            with self.assertRaises(ValueError):
                night.local_checkpoint(root, night.ARCHIVE_SOURCE)
            latest.touch()
            with self.assertRaises(ValueError):
                night.local_checkpoint(root)
            cfg = dict(run_dir=str(root), resume="", init_model="", policy_only_abi=1)
            for invalid in (dict(cfg, run_dir=str(root/"other")),
                            dict(cfg, resume=str(night.ARCHIVE_SOURCE)),
                            dict(cfg, init_model="warm.pt"), dict(cfg, policy_only_abi=True),
                            {k:v for k,v in cfg.items() if k!="policy_only_abi"}):
                (root/"config.json").write_text(json.dumps(invalid),encoding="utf8")
                with self.assertRaises(ValueError):
                    night.local_checkpoint(root)
            for source in ("", str(latest)):
                (root/"config.json").write_text(json.dumps(dict(cfg,resume=source)),encoding="utf8")
                self.assertEqual(night.local_checkpoint(root), latest)
                self.assertEqual(night.local_checkpoint(root, latest), latest)
            with self.assertRaises(ValueError):
                night.local_checkpoint(root, root/"other/latest.pt")
            (root/"plan.json").write_text(json.dumps(dict(parent=night.ARCHIVE_SHA)))
            with self.assertRaises(ValueError):
                night.prepare(root)
            self.assertFalse((root/"code").exists())

    def test_frozen_resume_validation_precedes_writes_and_parameter_loading(self):
        import night_train as night
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            night.prepare(root)
            code = (root/"code/train_v3.py").read_text(encoding="utf8")
            self.assertNotIn(night.ARCHIVE_SHA, code)
            self.assertNotIn("weights_only=False", code)
            self.assertIn("args.policy_only_abi = be.POLICY_ONLY_ABI", code)
            self.assertLess(code.index("require_night_parent(checked_resume)"),
                            code.index('with open(run_dir / "config.json"'))
            self.assertLess(code.index("check_origin(args.run_dir, saved)"),
                            code.index("policy.load_state_dict"))

    def test_speed_counts_only_non_movement_rows(self):
        from night_pace import update_speed
        sample = update_speed(8192, [4000, 3, 800, 4, 192, 100], 60., 22., 19., 14.)
        self.assertEqual(sample["nonmove_rows"], 3200)
        self.assertEqual(sample["learn_excluding_rest_s"], 8.)
        self.assertAlmostEqual(sample["nonmove_per_s"], 3200/60)
        self.assertAlmostEqual(sample["nonmove_per_active_s"], 3200/27)
        with self.assertRaises(ValueError):
            update_speed(2, [3, 0, 0, 0, 0, 0], 60., 22., 19., 14.)

    def test_config_literals_and_shell(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "work"
            root.mkdir()
            (root / "example.py").write_text('cfg = {"auto_' + 'order": True}')
            (root / "example.ps1").write_text("auto_" + "card_order = $true")
            (root / "json.ps1").write_text("""$config = '{"auto_""" + """order":true}'""")
            (root / "prior.ps1").write_text("[double]$Pv" + "Prior = 32.0,")
            bad, _ = audit.scan_sources(root)
            self.assertEqual(len(bad), 4, bad)

    def test_terminal_reward_contract_is_complete_and_terminal_only(self):
        from voucher_train import ENV
        self.assertEqual(audit.audit_env(dict(ENV), require_complete_rewards=True), [])
        self.assertEqual(audit.reward_contract_problems(dict(ENV), require_complete=True), [])
        for key in audit.REWARD_ZERO_FIELDS:
            probs = audit.reward_contract_problems(
                dict(ENV, **{key: 0.05}), require_complete=True)
            self.assertTrue(any(key in p for p in probs), (key, probs))
        for key, value in (
                ("reward_win_bonus", 2.0), ("reward_loss_fixed", -0.5),
                ("reward_loss_fixed", None), ("reward_margin_decades", 2.0),
                ("reward_blind_scale_with_ante", True),
                ("reward_blind_scale_with_ante", None),
                ("reward_blind_scale_with_ante", 0)):
            probs = audit.reward_contract_problems(
                dict(ENV, **{key: value}), require_complete=True)
            self.assertTrue(any(key in p for p in probs), (key, value, probs))
        for value in (True, False, None, float("nan"), float("inf"), float("-inf")):
            probs = audit.reward_contract_problems(
                dict(ENV, live_progress=value), require_complete=True)
            self.assertTrue(any("live_progress" in p for p in probs), (value, probs))
        for key in audit.REWARD_CONTRACT_FIELDS:
            env = dict(ENV)
            env.pop(key)
            probs = audit.reward_contract_problems(env, require_complete=True)
            self.assertTrue(any("missing" in p and key in p for p in probs), (key, probs))
        for key in ("reward_unknown", "reward_survival_bonus"):
            probs = audit.reward_contract_problems(
                dict(ENV, **{key: 1.0}), require_complete=True)
            self.assertTrue(any(key in p for p in probs), (key, probs))
        legacy = dict(move_budget=8, hand_move_budget=8, obs_version=5,
                      auto_card_order=False, auto_order=False, ordered_targets=True)
        self.assertEqual(audit.audit_env(legacy), [])

    def test_env_cli_requires_complete_reward_contract(self):
        import contextlib
        import io
        import json
        from voucher_train import ENV
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(audit.main(["--env-json", json.dumps(dict(ENV))]), 0)
            self.assertEqual(audit.main(["--env-json", json.dumps({"obs_version": 5})]), 1)

    def test_fallback_before_restart_still_fails(self):
        import json
        from voucher_train import ENV
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"config.json").write_text(json.dumps({"env_json": ENV}))
            (root/"progress.csv").write_text("global_step,fallback\n8192,1\n16384,0\n")
            self.assertTrue(any("fallback" in p for p in audit.audit_run(root)))

    def test_invalid_budgets(self):
        from voucher_train import ENV
        for key in ("move_budget", "hand_move_budget"):
            for value in (-1, 1.5, True):
                self.assertTrue(audit.audit_env(dict(ENV, **{key: value})))

    def test_no_override_entry_points(self):
        import balatro_env as be
        self.assertEqual(be.POLICY_ONLY_ABI, 1)
        for cls in (be.BalatroEnv, be.BalatroVecEnv):
            for field in ("tactics_stats", "expert_actions", "set_build_goals"):
                self.assertFalse(hasattr(cls, field))
        for revision in (3,4,5):
            for k, value in (("auto_order", True), ("auto_card_order", True),
                             ("mask_unmodeled_skips", True), ("ordered_targets", False),
                             ("tactician", "heuristic"), ("build_goal", "pair"),
                             ("reward_type_play", {"pair": 1})):
                cfg = {"obs_version":revision, k:value}
                for factory, args in ((be.BalatroEnv, (cfg,)), (be.BalatroVecEnv, (2,cfg))):
                    with self.subTest(key=k, version=revision), self.assertRaises(ValueError):
                        factory(*args)

    def test_legacy_markers_cannot_exempt_forcing(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"old.py"
            p.write_text("# LEGACY_" + "FORCED_ORDER_OK\n" + "auto_" + "order=True")
            bad, exempt = audit.scan_sources(tmp)
            self.assertEqual(len(bad), 2)
            self.assertFalse(exempt)

    def test_manual_night_config(self):
        import night_train
        import json
        cmd = night_train.command(Path("."), Path("example"))
        self.assertNotIn("--self-branch-weight", cmd)
        self.assertNotIn("--p1-zero-time-moves", cmd)
        trial = night_train.command(Path("."), Path("example"), branch_weight=0., zero_time=True)
        self.assertIn("--p1-zero-time-moves", trial)
        self.assertEqual(float(trial[trial.index("--self-branch-weight")+1]), 0.)
        with self.assertRaises(ValueError):
            night_train.command(Path("."), Path("example"), night=False, branch_weight=.1)
        self.assertFalse(audit.audit_command(cmd))
        self.assertEqual(json.loads(cmd[cmd.index("--env-json")+1])["hand_move_budget"], 8)
        other = night_train.command(Path("."), Path("example"), night=False)
        self.assertNotIn("--p1-enabled", other)
        self.assertNotIn("hand_move_budget", json.loads(other[other.index("--env-json")+1]))

    def test_frozen_trainers_compile(self):
        import night_train
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            night_train.prepare(root)
            code = (root/"code/train_v3.py").read_text(encoding="utf8")
            self.assertIn("require_night_parent(", code)
            self.assertIn("pace.record_update(", code)
            self.assertIn("branches.observe(", code)
            self.assertIn("normalized_adjust=branches.adjust", code)
            self.assertNotIn("adv = branches.adjust(adv)", code)
            self.assertNotIn("coach_fit", code)
            self.assertNotIn("teacher_v2", code)
            self.assertIn("pace.gap_rest", (root/"code/train_v3.py").read_text(encoding="utf8"))
