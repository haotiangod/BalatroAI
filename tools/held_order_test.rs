//! Independent scoring checks for the public Forkei debug engine.
//! All fixtures play a single ordinary Ace for 16 chips and 1 starting Mult.
use balatro_engine::{
    card::{Enhancement as E, Seal},
    game::Game,
    preview::PreviewMode,
    scoring::BossState,
};

type Face = (&'static str, E, bool);
const J: Face = ("C_J", E::None, false);
const Q1: Face = ("D_Q", E::None, false);
const Q2: Face = ("C_Q", E::None, false);
const QR: Face = ("H_Q", E::Steel, true);
const K: Face = ("S_K", E::Steel, false);

fn board(held: &[Face], boss: Option<&str>, smeared: bool) -> Game {
    let mut g = Game::new_run("HELDTEST");
    for key in ["j_shoot_the_moon", "j_mime", "j_raised_fist"] {
        g.debug_add_joker(key, None);
    }
    if smeared {
        g.debug_add_joker("j_smeared", None);
    }
    g.select_blind();
    g.blind.as_mut().unwrap().chips = 1e12;
    g.hand.clear();
    let ace = if boss == Some("bl_goad") {
        "H_A"
    } else {
        "S_A"
    };
    g.debug_add_hand_card(ace, E::None, None);
    for &(front, enhancement, red) in held {
        g.debug_add_hand_card(front, enhancement, red.then_some(Seal::Red));
    }
    if let Some(key) = boss {
        let b = BossState::new(key);
        for card in &mut g.hand {
            b.debuff_card(card, smeared, false);
        }
        g.blind.as_mut().unwrap().boss = Some(b);
    }
    assert!(!g.hand[0].debuff);
    g
}

// The independent calculation uses a reversed minimum to break ties and a
// closed-form repeated affine map, without calling the engine's score helpers.
fn expected(g: &Game) -> f64 {
    let cards = &g.hand[1..];
    let lowest = (0..cards.len())
        .rev()
        .filter(|&i| cards[i].enhancement != E::Stone)
        .min_by_key(|&i| cards[i].id);
    let mut mult = 1.;
    for (i, card) in cards.iter().enumerate() {
        if card.debuff || card.enhancement == E::Stone {
            continue;
        }
        let face = match card.id {
            14 => 11,
            11..=13 => 10,
            n => n,
        };
        let plus = (if card.id == 12 { 13 } else { 0 }
            + if Some(i) == lowest { 2 * face } else { 0 }) as f64;
        // Normal + Mime, with one more complete trigger for a red seal.
        let red = card.seal == Some(Seal::Red);
        let (factor, weight) = match (card.enhancement == E::Steel, red) {
            (true, true) => (3.375, 4.75),
            (true, false) => (2.25, 2.5),
            (false, true) => (1., 3.),
            (false, false) => (1., 2.),
        };
        mult = factor * mult + weight * plus;
    }
    mult
}

fn check(g: &Game, name: &str) -> f64 {
    let m = expected(g);
    let score = (16. * m).floor();
    let p = g.preview_play(&[0], PreviewMode::LuckFree);
    assert!(p.valid && !p.luck_dependent && !p.pre_scoring_random);
    assert_eq!(
        (p.chips, p.mult, p.score),
        (16., m, score),
        "preview {name}"
    );
    let mut copy = g.clone();
    let result = copy.play(vec![0]);
    assert_eq!(
        (result.chips, result.mult, result.score),
        (16., m, score),
        "play {name}"
    );
    assert_eq!(copy.chips - g.chips, score);
    if !name.is_empty() {
        println!("{name}: mult={m} score={score} preview={}", p.score);
    }
    score
}

#[test]
fn drag_same_j_left_over_three_queens() {
    let mut g = board(&[Q1, Q2, QR, J], None, false);
    let j_id = g.hand[4].sort_id;
    let qr_id = g.hand[3].sort_id;
    assert_eq!(check(&g, "QQQJ"), 4490.);
    for (i, label) in [(4, "QQJQ"), (3, "QJQQ"), (2, "JQQQ")] {
        assert!(g.move_hand_card(i, i - 1));
        assert_eq!(g.hand[i - 1].sort_id, j_id);
        let qr = g.hand.iter().find(|c| c.sort_id == qr_id).unwrap();
        assert_eq!((qr.enhancement, qr.seal), (E::Steel, Some(Seal::Red)));
        assert_eq!(check(&g, label), 6010.);
    }
    g.hand.remove(1);
    assert_eq!(check(&g, "QQQ (without J)"), 5370.);
    assert!(g.move_hand_card(3, 2));
    check(&g, "QQQ (red Steel Q second)");
}

#[test]
fn j_and_queen_variants() {
    for (tag, held) in [
        ("Q J steel-K", [Q1, J, K]),
        ("J Q steel-K", [J, Q1, K]),
        ("Q steel-J steel-K", [Q1, ("C_J", E::Steel, false), K]),
        ("steel-J Q steel-K", [("C_J", E::Steel, false), Q1, K]),
        ("Q steel-Q steel-K", [Q1, ("C_Q", E::Steel, false), K]),
        ("steel-Q Q steel-K", [("C_Q", E::Steel, false), Q1, K]),
        ("Q red-steel-Q steel-K", [Q1, QR, K]),
    ] {
        check(&board(&held, None, false), tag);
    }
}

#[test]
fn suit_changes_wild_stone_and_debuffed_lowest() {
    for (suit, boss) in [
        ("S_Q", "bl_goad"),
        ("C_Q", "bl_club"),
        ("D_Q", "bl_window"),
        ("H_Q", "bl_head"),
    ] {
        let held = [J, Q1, Q2, (suit, E::Steel, true)];
        assert_eq!(check(&board(&held, None, false), suit), 6010.);
        let g = board(&held, Some(boss), false);
        assert!(g.hand[4].debuff);
        check(&g, boss);
    }
    let mut tie = board(&[Q1, Q2, QR], Some("bl_head"), false);
    assert_eq!(check(&tie, "debuffed rightmost Q"), 848.);
    tie.hand.swap(2, 3);
    assert_eq!(check(&tie, "active rightmost Q"), 1488.);
    let held = [Q1, ("S_Q", E::Wild, true), ("H_2", E::Stone, true), QR];
    let ordinary = board(&held, None, false);
    check(&ordinary, "wild Q + stone 2");
    let g = board(&held, Some("bl_head"), false);
    assert_eq!(
        g.hand[1..].iter().map(|c| c.debuff).collect::<Vec<_>>(),
        [false, true, false, true]
    );
    assert_eq!(check(&g, "Head"), 432.);
    let smeared = board(&held, Some("bl_head"), true);
    assert!(smeared.hand[1].debuff);
    assert_eq!(check(&smeared, "Head + Smeared"), 16.);
}

#[test]
fn all_orders_of_three_to_six_held_cards() {
    fn visit(g: &mut Game, pos: usize) -> usize {
        if pos == g.hand.len() {
            check(g, "");
            return 1;
        }
        let mut n = 0;
        for i in pos..g.hand.len() {
            g.hand.swap(pos, i);
            n += visit(g, pos + 1);
            g.hand.swap(pos, i);
        }
        n
    }
    let cards = [Q1, Q2, QR, J, K, ("D_J", E::Steel, true)];
    let mut n = 0;
    for len in 3..=6 {
        n += visit(&mut board(&cards[..len], None, false), 1);
    }
    assert_eq!(n, 870);
    println!("{n} ordered hands matched both preview and play");
}

fn variant(key: &'static str, bits: usize) -> Face {
    (
        key,
        if bits & 1 == 0 { E::None } else { E::Steel },
        bits & 2 != 0,
    )
}

#[test]
fn only_three_queens() {
    // No kicker, no other held card. Keep a record for every ordered pattern.
    // Changing suits does not move a card's upgrade or seal to another slot.
    let keys = ["D_Q", "C_Q", "H_Q", "S_Q"];
    let mut scores = [0.; 64];
    let mut trials = 0;
    for (code, result) in scores.iter_mut().enumerate() {
        let types = [code & 3, (code >> 2) & 3, code >> 4];
        for &a in &keys {
            for &b in &keys {
                for &c in &keys {
                    if a == b || a == c || b == c {
                        continue;
                    }
                    let q = [
                        variant(a, types[0]),
                        variant(b, types[1]),
                        variant(c, types[2]),
                    ];
                    let g = board(&q, None, false);
                    let score = check(&g, "");
                    if *result == 0. {
                        *result = score;
                        let label: String = types.map(|x| ['O', 'S', 'R', 'T'][x]).iter().collect();
                        println!("QQQ_ROW,{label},{},{}", expected(&g), score);
                    }
                    assert_eq!(score, *result);
                    trials += 1;
                }
            }
        }
    }
    assert_eq!(trials, 1536);
    // Drag the same three physical cards through a cycle of adjacent swaps.
    for code in 0..64 {
        let mut order = [code & 3, (code >> 2) & 3, code >> 4];
        let mut g = board(
            &[
                variant(keys[0], order[0]),
                variant(keys[1], order[1]),
                variant(keys[2], order[2]),
            ],
            None,
            false,
        );
        let mut ids = [g.hand[1].sort_id, g.hand[2].sort_id, g.hand[3].sort_id];
        for left in [0, 1, 0, 1, 0, 1] {
            assert!(g.move_hand_card(left + 2, left + 1));
            order.swap(left, left + 1);
            ids.swap(left, left + 1);
            for i in 0..3 {
                let card = &g.hand[i + 1];
                assert_eq!(card.sort_id, ids[i]);
                assert_eq!(card.enhancement == E::Steel, order[i] & 1 == 1);
                assert_eq!(card.seal == Some(Seal::Red), order[i] & 2 == 2);
            }
            assert_eq!(
                check(&g, ""),
                scores[order[0] + 4 * order[1] + 16 * order[2]]
            );
        }
    }
    // Index bits are ordered from the leftmost card to the rightmost.
    assert_eq!(
        [0, 1, 4, 16, 5, 17, 20, 21].map(|i| scores[i]),
        [1904., 2028., 2548., 3228., 2827., 3507., 4677., 5304.]
    );
}

#[test]
fn extra_queens_and_joker_order() {
    let mut cases = 0;
    for n in 3..=6 {
        // Additional copies of a Queen are allowed. Keep the same physical
        // Queen when dragging it across ties, with both upgrades attached.
        let mut held = vec![Q1; n];
        held.push(QR);
        let mut g = board(&held, None, false);
        let id = g.hand[n + 1].sort_id;
        for slot in (1..=n + 1).rev() {
            if slot <= n {
                assert!(g.move_hand_card(slot + 1, slot));
            }
            assert_eq!(g.hand[slot].sort_id, id);
            let score = check(&g, "");
            for i in 0..3 {
                for j in 1..=2 {
                    let mut trial = g.clone();
                    if i != 0 {
                        assert!(trial.move_joker(i, 0));
                    }
                    if j != 1 {
                        assert!(trial.move_joker(j, 1));
                    }
                    assert_eq!(check(&trial, ""), score);
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 132);
}

#[test]
fn move_one_card_through_every_steel_and_seal_placement() {
    // Compare four positions with *the same* three Queens. Extra held
    // ranks span below, tied with, and above Q. Do not use card names to
    // identify the moving card, which can itself be an extra Queen.
    let mut count = 0;
    let mut j_counts = [[0usize; 3]; 4];
    for pattern in 0..64 {
        let queens = [
            variant("D_Q", pattern),
            variant("C_Q", pattern >> 2),
            variant("H_Q", pattern >> 4),
        ];
        let q_only = check(&board(&queens, None, false), "");
        for front in ["S_2", "S_9", "S_T", "S_J", "S_Q", "S_K", "H_A"] {
            for bits in 0..4 {
                let mut held = queens.to_vec();
                held.push(variant(front, bits));
                let mut g = board(&held, None, false);
                let token = g.hand[4].sort_id;
                let mut scores = [0.; 4];
                for slot in (1..=4).rev() {
                    if slot < 4 {
                        assert!(g.move_hand_card(slot + 1, slot));
                    }
                    assert_eq!(g.hand[slot].sort_id, token);
                    scores[slot - 1] = check(&g, "");
                    count += 1;
                    if front == "S_J" {
                        let s = scores[slot - 1];
                        j_counts[bits][if s < q_only {
                            0
                        } else if s == q_only {
                            1
                        } else {
                            2
                        }] += 1;
                        // Same starting hand, play A plus non-scoring J. It must
                        // reproduce the three-queen control without removing a card.
                        let preview = g.preview_play(&[0, slot], PreviewMode::LuckFree);
                        assert_eq!(preview.score, q_only);
                        assert_eq!(g.clone().play(vec![0, slot]).score, q_only);
                    }
                }
                if front == "S_J" && matches!(pattern, 0 | 3 | 12 | 48 | 63) {
                    println!(
                        "Q bits {pattern:02} J bits {bits} left to right {scores:?} QQQ {q_only}"
                    );
                }
            }
        }
    }
    assert_eq!(count, 7168);
    for row in j_counts {
        assert_eq!(row.iter().sum::<usize>(), 256);
    }
    println!(
        "{count} four-card trials. Compared with keeping QQQ [lower,equal,higher]: {j_counts:?}"
    );
}
