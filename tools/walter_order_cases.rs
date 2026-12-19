//! Synthetic paired positions for the offline probe only. Both orders have
//! the same visible cards, inventory, target and blank policy history.
use super::*;
use jackdaw_core::{card::Seal, rng::RollBound};

struct Case {
    label: String,
    hand_kind: &'static str,
    target: usize,
    lane: Lane,
}

fn setup(
    label: &str,
    kind: &'static str,
    target: usize,
    keys: &[&str],
    hand: &[(&str, &str)],
) -> Case {
    let mut lane = Lane::new("XC000000".into());
    lane.g.step_in_place(&Action::SelectBlind).unwrap();
    let a = &lane.g.gs.areas;
    let ids: Vec<_> = hand
        .iter()
        .map(|&(front, _)| {
            let f = jackdaw_data::card_by_key(front).unwrap();
            a.hand()
                .iter()
                .chain(a.deck().iter())
                .find(|c| c.base.unwrap().front == f)
                .unwrap()
                .sort_id
        })
        .collect();
    lane.g.debug_set_hand(&ids).unwrap();
    let s = &mut lane.g.gs;
    s.blind.as_mut().unwrap().chips = target as f64;
    s.hand_size = hand.len() as f64;
    for (i, &(front, enh)) in hand.iter().enumerate() {
        let mut c = Card::new(
            ids[i],
            jackdaw_data::center_by_key(enh).unwrap(),
            jackdaw_data::card_by_key(front),
            0.,
            &CostContext::default(),
        );
        c.added_to_deck = true;
        s.areas.hand_mut()[i] = c;
    }
    for key in keys {
        let mut c = Card::new(
            s.next_sort_id(),
            jackdaw_data::center_by_key(key).unwrap(),
            None,
            0.,
            &CostContext::default(),
        );
        c.added_to_deck = true;
        s.areas.push(AreaId::Jokers, c);
    }
    Case {
        label: label.into(),
        hand_kind: kind,
        target,
        lane,
    }
}

fn pairs() -> Vec<Case> {
    let mut cases = Vec::new();
    for (face, goal) in [("j_triboulet", 6000), ("j_photograph", 4000)] {
        for variant in ["splash", "without_splash", "lucky", "eight"] {
            let mut keys = vec![face, "j_fibonacci"];
            if variant != "without_splash" {
                keys.insert(0, "j_splash");
            }
            let first = if variant == "lucky" {
                "m_lucky"
            } else {
                "c_base"
            };
            let mut cards = [
                ("S_A", first),
                ("H_A", "c_base"),
                ("C_A", "c_base"),
                ("D_Q", first),
                ("C_Q", "c_base"),
            ];
            for order in ["AAAQQ", "QQAAA"] {
                let mut hand = cards.to_vec();
                if variant == "eight" {
                    hand.extend([("D_3", "c_base"), ("C_6", "c_base"), ("H_9", "c_base")]);
                }
                cases.push(setup(
                    &format!("{face}/{variant}/{order}"),
                    "full_house",
                    goal,
                    &keys,
                    &hand,
                ));
                cards.rotate_left(3);
            }
        }
        for splash in [true, false] {
            let mut keys = vec![face, "j_fibonacci"];
            if splash {
                keys.insert(0, "j_splash");
            }
            let mut cards = [("S_A", "c_base"), ("D_Q", "c_base"), ("C_Q", "c_base")];
            for order in ["AQQ", "QQA"] {
                let variant = if splash { "splash" } else { "without_splash" };
                cases.push(setup(
                    &format!("pair/{face}/{variant}/{order}"),
                    "pair",
                    700,
                    &keys,
                    &cards,
                ));
                cards.rotate_left(1);
            }
        }
    }
    for (variant, x, y) in [
        ("separate", ("H_2", "c_base"), ("D_K", "m_steel")),
        ("same_card", ("H_2", "m_steel"), ("D_K", "c_base")),
        ("tie", ("H_2", "c_base"), ("D_2", "m_steel")),
        ("tie_debuff", ("H_2", "c_base"), ("D_2", "m_steel")),
        ("same_red", ("H_2", "m_steel"), ("D_K", "c_base")),
    ] {
        for (suffix, a, b) in [("xy", x, y), ("yx", y, x)] {
            let mut c = setup(
                &format!("fist/{variant}/{suffix}"),
                "high_card",
                180,
                &["j_mime", "j_raised_fist"],
                &[("S_A", "c_base"), a, b],
            );
            let s = &mut c.lane.g.gs;
            let j = if suffix == "xy" { 1 } else { 2 };
            if variant == "same_red" {
                s.areas.hand_mut()[j].seal = Some(Seal::Red);
            }
            if variant == "tie_debuff" {
                s.areas.hand_mut()[j].debuff = true;
            }
            cases.push(c);
        }
    }
    cases
}

fn fixed_play(case: &Case, view: &Lane) -> Vec<usize> {
    view.g
        .gs
        .areas
        .hand()
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            c.get_id() == Some(14) || (case.hand_kind != "high_card" && c.get_id() == Some(12))
        })
        .map(|(i, _)| i)
        .collect()
}

fn fixed_score(case: &Case, view: &Lane, bound: RollBound) -> Result<Value, String> {
    let mut game = view.g.clone();
    game.set_roll_bound(Some(bound));
    game.set_record_scoring(true);
    game.step_in_place(&Action::PlayHand(fixed_play(case, view)))
        .map_err(|e| format!("{e:?}"))?;
    let score = game.gs.sim.last_score.as_ref().ok_or("no score")?;
    let events = &game.last_play().ok_or("no trace")?.events;
    let mut path = Vec::new();
    let mut targets = Vec::new();
    for e in events {
        if e.mult.is_some() || e.x_mult.is_some() {
            path.push(e.hand_mult);
            if e.mult == Some(4.)
                && let Some(id) = e.target
            {
                targets.push(
                    view.g
                        .gs
                        .areas
                        .hand()
                        .iter()
                        .position(|c| c.sort_id == id)
                        .ok_or("unknown held card")?,
                );
            }
        }
    }
    Ok(
        json!({"chips":score.chips,"mult":score.mult,"total":score.total,
        "multipliers":path,"fist_slots":targets}),
    )
}

fn describe(c: &Case, view: &Lane) -> Result<Value, String> {
    let low = fixed_score(c, view, RollBound::Low)?;
    let high = fixed_score(c, view, RollBound::High)?;
    let lo = low["total"].as_f64().unwrap();
    let hi = high["total"].as_f64().unwrap();
    // Only for these two Lucky cards. Each trigger adds 20 before its
    // card's Jokers, no extra triggers and no fractional score rounding.
    let mean = if c.label.contains("/lucky/") {
        lo + 0.2 * (hi - lo)
    } else {
        lo
    };
    Ok(json!({"case":c.label,"target":c.target,"low":low,"high":high,"mean":mean}))
}

// This separate protocol only runs on hand-built fixtures. Discard, play,
// sell, etc. end observation. A policy-selected move alone advances a copy.
pub(super) fn run() -> Result<(), String> {
    send(json!(PROTOCOL));
    let mut cases = pairs();
    let template = Lane::new("PUBLIC".into()).g;
    let mut input = io::stdin().lock().lines();
    for step in 0..=8 {
        let lanes: Vec<_> = cases.iter().map(|c| c.lane.clone()).collect();
        let b = Batch::new(&lanes, Some(&template))?;
        let info: Vec<_> = cases
            .iter()
            .zip(&b.views)
            .map(|(c, v)| describe(c, v))
            .collect::<Result<_, _>>()?;
        send(json!({"dims":b.dims,"obs":b.obs,"info":info}));
        if step == 8 {
            break;
        }
        let actions = loop {
            let Some(line) = input.next() else {
                return Ok(());
            };
            let rows: Vec<Vec<i32>> = serde_json::from_str(&line.map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            if rows.first().and_then(|r| r.first()) == Some(&-1) {
                break rows;
            }
            send(b.pointers(&rows)?);
        };
        if actions.len() != cases.len() {
            return Err("one policy command per case".into());
        }
        for (i, r) in actions.iter().enumerate() {
            b.validate(i, r, false)?;
        }
        let mut next = Vec::new();
        let mut scores = Vec::new();
        for (i, (mut case, r)) in cases.into_iter().zip(actions).enumerate() {
            scores.push(if r[1] == 0 {
                Some(order::score(&b.views[i], &r[3..]).ok_or("invalid policy play")?)
            } else {
                None
            });
            if (15..=20).contains(&r[1]) {
                case.lane.apply(&r, b.dims, &b.masks[i])?;
                next.push(case);
            }
        }
        send(json!(scores));
        if next.is_empty() {
            break;
        }
        cases = next;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_positions_preserve_cards_and_reveal_order_dependencies() {
        let cases = pairs();
        let template = Lane::new("PUBLIC".into()).g;
        for pair in cases.chunks_exact(2) {
            let lanes: Vec<_> = pair.iter().map(|c| c.lane.clone()).collect();
            let b = Batch::new(&lanes, Some(&template)).unwrap();
            assert_eq!(b.obs[0][7], b.obs[1][7]);
            for (c, v) in pair.iter().zip(&b.views) {
                let d = describe(c, v).unwrap();
                println!("{}", d);
                let name = c.label.as_str();
                let expected = if name.starts_with("j_triboulet") {
                    if name.ends_with("AAAQQ") {
                        10416.
                    } else {
                        3720.
                    }
                } else if name.starts_with("j_photograph") {
                    if name.ends_with("AAAQQ") {
                        5208.
                    } else {
                        2976.
                    }
                } else if name.starts_with("pair/") {
                    match (
                        name.contains("triboulet"),
                        name.contains("without_splash"),
                        name.ends_with("AQQ"),
                    ) {
                        (true, true, _) => 240.,
                        (false, true, _) => 120.,
                        (true, false, true) => 1640.,
                        (true, false, false) => 656.,
                        (false, false, true) => 820.,
                        (false, false, false) => 492.,
                    }
                } else {
                    match name {
                        "fist/separate/xy" => 324.,
                        "fist/separate/yx" => 164.,
                        "fist/same_card/xy" | "fist/same_card/yx" | "fist/tie/xy"
                        | "fist/tie_debuff/xy" => 196.,
                        "fist/tie/yx" => 164.,
                        "fist/tie_debuff/yx" => 36.,
                        "fist/same_red/xy" | "fist/same_red/yx" => 358.,
                        _ => panic!("unexpected case"),
                    }
                };
                assert_eq!(d["low"]["total"], expected, "{name}");
                if name.starts_with("fist/") {
                    let mut swapped = v.clone();
                    swapped.g.gs.areas.swap(AreaId::Jokers, 0, 1);
                    assert_eq!(fixed_score(c, &swapped, RollBound::Low).unwrap(), d["low"]);
                    if name.contains("/tie/") {
                        assert_eq!(d["low"]["fist_slots"], json!([2, 2]));
                    }
                }
                if name.contains("/lucky/") {
                    let gain = match (name.starts_with("j_triboulet"), name.ends_with("AAAQQ")) {
                        (true, true) => 160.,
                        (true, false) => 100.,
                        (false, true) => 80.,
                        (false, false) => 60.,
                    };
                    assert_eq!(d["high"]["total"], expected + 93. * gain);
                    assert_eq!(d["mean"], expected + 93. * gain / 5.);
                } else {
                    assert_eq!(d["low"], d["high"]);
                }
            }
        }
    }
}
