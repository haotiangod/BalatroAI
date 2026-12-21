//! Check the played card after scoring, not just this hand's score.
use balatro_engine::{card::Enhancement as E, game::Game};

#[test]
fn golden_face_can_be_drained_and_replated() {
    for face in ["S_J", "H_Q", "D_K"] {
        for mask_first in [true, false] {
            let mut game = Game::new_run("GOLDORDER");
            let mut order = ["j_midas_mask", "j_vampire"];
            if !mask_first {
                order.reverse();
            }
            for joker in order {
                game.debug_add_joker(joker, None);
            }
            game.select_blind();
            game.blind.as_mut().unwrap().chips = 10000.;
            game.hand.clear();
            game.debug_add_hand_card(face, E::Gold, None);
            game.debug_add_hand_card("S_2", E::None, None);
            let id = game.hand[0].sort_id;
            let result = game.play(vec![0]);
            let card = game.discard_pile.iter().find(|c| c.sort_id == id).unwrap();
            let vamp = &game.jokers[usize::from(mask_first)];
            assert_eq!(result.score, 16.);
            assert!((vamp.x_mult - 1.1).abs() < 1e-8);
            assert_eq!(card.enhancement, if mask_first { E::None } else { E::Gold });
            println!("{face} {order:?} score={} vampire={} final={:?}",
                     result.score, vamp.x_mult, card.enhancement);
        }
    }
}
