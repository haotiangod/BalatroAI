// Auxiliary worker only. No code here runs in the overnight simulator.
fn trial_score(view: &Lane, chosen: &[i32], swap: Option<usize>) -> Option<f64> {
    if view.g.gs.phase != Phase::SelectingHand || !(1..=5).contains(&chosen.len()) {
        return None;
    }
    let mut game = view.g.clone();
    if let Some(i) = swap {
        if i + 1 >= game.gs.areas.jokers().len() {
            return None;
        }
        game.gs.areas.swap(AreaId::Jokers, i, i + 1);
    }
    let mut play: Vec<_> = chosen.iter().map(|&n| n as usize).collect();
    play.sort_unstable();
    if play.last().copied()? >= game.gs.areas.hand().len() || play.windows(2).any(|p| p[0] == p[1])
    {
        return None;
    }
    game.set_roll_bound(Some(jackdaw_core::rng::RollBound::Low));
    game.step(&Action::PlayHand(play)).ok()?;
    let score = game.gs.sim.last_score?.total;
    score.is_finite().then_some(score.max(0.0))
}

fn diagnostic(
    stream: &Stream,
    batch: &Batch,
    template: &Game,
    scratch: &mut Option<Batch>,
    req: &Value,
) -> Result<Value, String> {
    match req["probe"].as_str() {
        Some("pointers") => {
            let rows: Vec<Vec<i32>> =
                serde_json::from_value(req["rows"].clone()).map_err(|_| "bad rows")?;
            scratch.as_ref().ok_or("missing trial")?.pointers(&rows)
        }
        Some("score") => {
            let b = scratch.take().ok_or("missing trial")?;
            let cmds: Vec<Vec<i32>> =
                serde_json::from_value(req["commands"].clone()).map_err(|_| "bad actions")?;
            if cmds.len() != 4 {
                return Err("need four policy actions".into());
            }
            let mut scores = Vec::new();
            for (i, c) in cmds.iter().enumerate() {
                b.validate(i, c, false)?;
                scores.push(if c[1] == 0 {
                    trial_score(&b.views[i], &c[3..], None)
                } else {
                    None
                });
            }
            Ok(json!(scores))
        }
        Some("joker") | Some("refill") => {
            *scratch = None;
            let lane = req["lane"].as_u64().ok_or("missing lane")? as usize;
            let cmd: Vec<i32> =
                serde_json::from_value(req["command"].clone()).map_err(|_| "bad action")?;
            batch.validate(lane, &cmd, false)?;
            let view = &batch.views[lane];
            if view.g.gs.phase != Phase::SelectingHand {
                return Ok(json!({"skip":"hidden or outside play"}));
            }
            if req["probe"] == "joker" {
                if cmd[1] != 0 {
                    return Err("need the policy play".into());
                }
                let n = view.g.gs.areas.jokers().len().saturating_sub(1);
                let offset = req["offset"].as_u64().unwrap_or(0) as usize;
                let alternatives: Vec<_> = (0..n.min(4))
                    .map(|k| {
                        let j = (offset % n + k) % n;
                        json!([j, j + 1, trial_score(view, &cmd[3..], Some(j))])
                    })
                    .collect();
                return Ok(
                    json!({"current":trial_score(view,&cmd[3..],None),"adjacent":alternatives}),
                );
            }
            if cmd[1] != 1 {
                return Err("need the policy discard".into());
            }
            let seed = req["seed"].as_u64().ok_or("missing independent seed")?;
            let Some(pile) = draw::public_deck(&stream.lanes[lane]) else {
                return Ok(json!({"skip":"ambiguous public inventory"}));
            };
            let mut trials = Vec::new();
            for w in 0..4 {
                let mut trial = view.clone();
                let s = &mut trial.g.gs;
                let public = &stream.lanes[lane].g.gs;
                s.hand_sort = public.hand_sort;
                s.last_tarot_planet = public.last_tarot_planet;
                s.areas.clear(AreaId::Deck);
                let mut cards = pile.clone();
                for c in &mut cards {
                    c.sort_id = s.next_sort_id();
                }
                s.areas.set(AreaId::Deck, cards);
                s.rng = Rng::new(&format!("REFILL-{seed}-{w}"));
                s.areas.shuffle(AreaId::Deck, &mut s.rng, "public-draw");
                if trial.apply(&cmd, batch.dims, &batch.masks[lane]).is_err()
                    || trial.g.gs.phase != Phase::SelectingHand
                    || trial.finish(0, None).is_some()
                {
                    return Ok(json!({"skip":"outside refill estimate"}));
                }
                trials.push(trial);
            }
            let next = Batch::new(&trials, Some(template))?;
            if next.obs.iter().any(|r| r[6] == true) {
                return Ok(json!({"skip":"new hidden hand"}));
            }
            let out = json!({"dims":next.dims,"obs":next.obs});
            *scratch = Some(next);
            Ok(out)
        }
        _ => Err("unrecognized diagnostic".into()),
    }
}

#[cfg(test)]
mod probe_tests {
    use super::*;
    #[test]
    fn paired_public_worlds_only_and_no_side_effects() {
        let mut s = Stream::new(vec!["ZX000000".into()]).unwrap();
        let l = &mut s.lanes[0];
        l.g.step_in_place(&Action::SelectBlind).unwrap();
        for key in ["j_joker", "j_duo"] {
            let c = Card::new(
                l.g.gs.next_sort_id(),
                jackdaw_data::center_by_key(key).unwrap(),
                None,
                0.,
                &CostContext::default(),
            );
            l.g.gs.areas.push(AreaId::Jokers, c);
        }
        let t = Lane::new("PUBLIC".into()).g;
        let before = s.lanes[0].g.gs.clone();
        let b = Batch::new(&s.lanes, Some(&t)).unwrap();
        let mut saved = None;
        let play = json!({"probe":"joker","lane":0,"command":[-1,0,-1,0]});
        let v = diagnostic(&s, &b, &t, &mut saved, &play).unwrap();
        assert!(v["current"].is_number() && v["adjacent"][0][2].is_number());
        let q = json!({"probe":"refill","lane":0,"command":[-1,1,-1,0,2],"seed":99});
        let a = diagnostic(&s, &b, &t, &mut saved, &q).unwrap();
        assert_eq!(a["obs"].as_array().unwrap().len(), 4);
        let req = json!({"probe":"score","commands":vec![vec![-1,0,-1,1];4]});
        assert!(diagnostic(&s, &b, &t, &mut saved, &req).unwrap()[0].is_number());
        assert_eq!(s.lanes[0].g.gs, before);
        s.lanes[0].g.gs.areas.swap(AreaId::Deck, 0, 1);
        s.lanes[0].g.gs.rng = Rng::new("OTHER");
        let b = Batch::new(&s.lanes, Some(&t)).unwrap();
        assert_eq!(a, diagnostic(&s, &b, &t, &mut saved, &q).unwrap());
        s.lanes[0].g.gs.areas.hand_mut()[0].facing = Facing::Back;
        let b = Batch::new(&s.lanes, Some(&t)).unwrap();
        assert!(diagnostic(&s, &b, &t, &mut saved, &play).unwrap()["skip"].is_string());
    }
}
