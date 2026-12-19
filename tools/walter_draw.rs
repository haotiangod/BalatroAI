// This file is included inside mod draw { use super::*; ... } by the training adapter.
// Use the original lane here, BEFORE the surrogate replaces all deck faces with twos.
// The only source of card data is the unordered public deck inventory below.
use jackdaw_core::card::{Base, Rank, Seal, Suit};
use jackdaw_data::{centers as c, CenterId};

const CENTERS: [CenterId; 9] = [
    c::C_BASE, c::M_BONUS, c::M_MULT, c::M_WILD, c::M_GLASS,
    c::M_STEEL, c::M_STONE, c::M_GOLD, c::M_LUCKY,
];
const EDITIONS: [EditionKind; 4] = [
    EditionKind::Foil, EditionKind::Holo, EditionKind::Polychrome, EditionKind::Negative,
];
const SEALS: [Seal; 4] = [Seal::Gold, Seal::Red, Seal::Blue, Seal::Purple];

// Rank (0 for Stone), printed suit, enhancement, edition, seal, exact permanent bonus.
// No identity, order, timestamps, boss history, debuff or original rank after a change.
type Key = ([u8; 5], u64);

fn inventory(lane: &Lane) -> Result<Vec<Key>, &'static str> {
    let s = &lane.g.gs;
    let a = &s.areas;
    if s.phase != Phase::SelectingHand {
        return Err("outside_hand");
    }
    // player_view.rs::deck counts wheel_flipped hand and discard cards as remaining.
    // The public count of these extra cards is observable but their assignments are not.
    // Discard normally faces back even after a fully visible play. Only the marker
    // above distinguishes unseen discards. Suppress the whole distribution on ambiguity.
    if a.unordered(&[AreaId::Hand, AreaId::Jokers, AreaId::Play])
        .any(|card| card.facing == Facing::Back)
        || a.unordered(&[AreaId::Hand, AreaId::Play, AreaId::Discard])
            .any(|card| card.wheel_flipped)
    {
        return Err("hidden");
    }
    if s.modifiers.contains_key("minus_hand_size_per_X_dollar") {
        return Err("variable_hand_limit");
    }
    let mut keys = Vec::with_capacity(a.deck().len());
    // Areas::unordered traverses arena slots, never the live draw order.
    for card in a.unordered(&[AreaId::Deck]) {
        let b = card.base.as_ref().ok_or("unknown_base")?;
        let rank = if card.is_stone() { 0 } else { b.id() };
        let suit = Suit::ALL.iter().position(|&x| x == b.suit).ok_or("unknown_suit")? as u8;
        let enh = CENTERS.iter().position(|&x| x == card.center).ok_or("unknown_center")? as u8;
        let ed = match card.edition {
            None => 0,
            Some(e) => 1 + EDITIONS.iter().position(|&x| x == e.kind).ok_or("unknown_edition")? as u8,
        };
        let seal = match card.seal {
            None => 0,
            Some(t) => 1 + SEALS.iter().position(|&x| x == t).ok_or("unknown_seal")? as u8,
        };
        let bonus = card.ability.perma_bonus;
        if !bonus.is_finite() {
            return Err("unknown_bonus");
        }
        keys.push(([rank, suit, enh, ed, seal], if bonus == 0. { 0 } else { bonus.to_bits() }));
    }
    keys.sort_unstable();
    Ok(keys)
}

// For independent sampled worlds only. The caller assigns FRESH ids and a separate
// shuffle. A Stone's synthetic Two is never exposed as an observed rank.
pub(super) fn public_deck(lane: &Lane) -> Option<Vec<Card>> {
    let keys = inventory(lane).ok()?;
    keys.into_iter().map(|([rank, suit, enh, ed, seal], bonus)| {
        let face = Base::front_for(Suit::ALL[suit as usize], Rank::from_id(rank.max(2))?);
        let mut card = Card::new(0, CENTERS[enh as usize], Some(face), 0., &CostContext::default());
        if ed > 0 {
            card.edition = Some(Edition::new(EDITIONS[ed as usize - 1]));
        }
        if seal > 0 {
            card.seal = Some(SEALS[seal as usize - 1]);
        }
        card.ability.perma_bonus = f64::from_bits(bonus);
        card.facing = Facing::Back;
        card.added_to_deck = true;
        Some(card)
    }).collect()
}

// flow.rs::draw_from_deck_to_hand, after discard increments discards_used.
// None means this discard count is unavailable, Some(0) means legal with no refill.
fn refill(hand: usize, limit: usize, pile: usize, k: usize, serpent: bool) -> Option<usize> {
    if !(1..=5).contains(&k) || k > hand {
        return None;
    }
    let kept = hand - k;
    let n = if kept == 0 && limit == 0 {
        0
    } else if serpent {
        3
    } else {
        limit.saturating_sub(kept)
    };
    Some(n.min(pile))
}

pub(super) fn draw_info(lane: &Lane) -> Value {
    let keys = match inventory(lane) {
        Ok(keys) => keys,
        Err(reason) => return json!({"why":reason}),
    };
    let s = &lane.g.gs;
    let serpent = s.blind.as_ref().is_some_and(|b| !b.disabled)
        && lane.g.blind_name() == "The Serpent";
    let mut cards = Vec::with_capacity(keys.len());
    for group in keys.chunk_by(|a, b| a == b) {
        let ([rank, suit, enh, ed, seal], bonus) = group[0];
        cards.push(json!([rank, suit, enh, ed, seal, f64::from_bits(bonus), group.len()]));
    }
    let n: [Option<usize>; 5] = std::array::from_fn(|i| {
        if s.current_round.discards_left <= 0. { return None; }
        refill(s.areas.hand().len(), lane.g.hand_limit() as usize, keys.len(), i + 1, serpent)
    });
    json!({"why":null, "total":keys.len(), "serpent":serpent, "n":n, "cards":cards})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Lane {
        let mut lane = Lane::new("DRAWTEST".into());
        lane.g.step_in_place(&Action::SelectBlind).unwrap();
        lane
    }

    #[test]
    fn refill_edges_and_serpent() {
        assert_eq!(refill(8, 8, 44, 2, false), Some(2));
        assert_eq!(refill(6, 8, 44, 1, false), Some(3));
        assert_eq!(refill(11, 8, 44, 2, false), Some(0));
        assert_eq!(refill(11, 8, 44, 1, true), Some(3));
        assert_eq!(refill(8, 8, 2, 5, true), Some(2));
        assert_eq!(refill(8, 8, 0, 1, false), Some(0));
        assert_eq!(refill(2, 8, 9, 3, false), None);
        assert_eq!(refill(8, 8, 9, 6, false), None);
        assert_eq!(refill(2, 0, 6, 2, true), Some(0));
    }

    #[test]
    fn public_multiset_ignores_order_rng_and_private_history() {
        let a = sample();
        let mut b = a.clone();
        b.g.gs.areas.swap(AreaId::Deck, 0, 1);
        b.g.gs.rng = Rng::new("UNRELATED");
        b.g.gs.areas.deck_mut()[0].base.as_mut().unwrap().times_played = 99.;
        assert_eq!(draw_info(&a), draw_info(&b));
        assert_eq!(public_deck(&a), public_deck(&b));
        assert_eq!(draw_info(&a)["total"], a.g.gs.areas.deck().len());
        let deck = public_deck(&b).unwrap();
        assert!(deck.iter().all(|card| card.sort_id == 0));
        b.g.gs.current_round.discards_left = 0.;
        assert_eq!(draw_info(&b)["n"], json!([null,null,null,null,null]));
    }

    #[test]
    fn uncertain_inputs_never_disclose_identity() {
        let mut a = sample();
        a.g.gs.areas.hand_mut()[0].facing = Facing::Back;
        let hidden = json!({"why":"hidden"});
        assert_eq!(draw_info(&a), hidden);
        assert!(public_deck(&a).is_none());
        let mut card = a.g.gs.areas.remove(AreaId::Hand, 0);
        card.wheel_flipped = true;
        a.g.gs.areas.push(AreaId::Discard, card);
        a.g.gs.areas.deck_mut()[0].seal = Some(Seal::Gold);
        assert_eq!(draw_info(&a), hidden);
        a.g.gs.areas.discard_mut()[0].wheel_flipped = false;
        assert!(public_deck(&a).is_some());
        let mut joker = Card::new(9901, c::J_JOKER, None, 0., &CostContext::default());
        joker.facing = Facing::Back;
        a.g.gs.areas.push(AreaId::Jokers, joker);
        assert_eq!(draw_info(&a), hidden);
    }

    #[test]
    fn duplicates_and_stone_faces() {
        let mut lane = sample();
        let mut first = Card::new(9911, c::M_STONE, jackdaw_data::card_by_key("H_A"), 0., &CostContext::default());
        let mut second = Card::new(9912, c::M_STONE, jackdaw_data::card_by_key("H_3"), 0., &CostContext::default());
        for card in [&mut first, &mut second] {
            card.ability.perma_bonus = 7.;
            card.seal = Some(Seal::Red);
            card.edition = Some(Edition::new(EditionKind::Holo));
        }
        lane.g.gs.areas.set(AreaId::Deck, vec![first, second]);
        assert_eq!(draw_info(&lane)["cards"], json!([[0,0,6,2,2,7.,2]]));
        lane.g.gs.areas.deck_mut()[1].ability.perma_bonus = 6.;
        assert_eq!(draw_info(&lane)["cards"].as_array().unwrap().len(), 2);
        assert_eq!(draw_info(&lane)["n"], json!([1,2,2,2,2]));
    }
}
