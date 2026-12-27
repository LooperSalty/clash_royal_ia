
// ============================================================================
// Added for clash-royal-ia (arena/live): put a position seen on a screen into a battle.
//
// head[0]      our elixir, 10000 per unit
// head[1..4]   deck index of each hand slot, -1 empty;  head[5] deck index of the next card, -1 unknown
// head[6..11]  life left, per mille: our left, right, king tower, then theirs (their left as we see it)
// units[7*i]   unit row, side (0 ours), x, y, life per mille, deploying (0/1), reserved
// ============================================================================
int32_t BattleEngine::live_set(BattleState& state, const int32_t* head, const int32_t* units, int32_t count) const {
    BattleStepContext& ctx = bind_ctx(state);
    MatchSide& ours = state.match.sides[0];
    ours.elixir = std::max(0, std::min(state.match.max_mana * ELIXIR_SCALE, head[0]));
    bool used[MAX_DECK_SIZE] = {};
    for (int32_t i = 0; i < HAND_SLOTS; ++i) {
        const int32_t card = head[1 + i];
        const bool good = card >= 0 && card < ours.deck_size && !used[card];
        ours.hand.slots[i] = good ? card : HAND_EMPTY;
        if (good) used[card] = true;
    }
    ours.hand.queue_size = 0;
    ours.hand.cooldown_ms = 0;
    if (head[5] >= 0 && head[5] < ours.deck_size && !used[head[5]]) {
        ours.hand.queue[ours.hand.queue_size++] = head[5];
        used[head[5]] = true;
    }
    for (int32_t card = 0; card < ours.deck_size; ++card)
        if (!used[card]) ours.hand.queue[ours.hand.queue_size++] = card;

    for (int32_t s = 0; s < BW_MAX_CHARACTERS; ++s) {
        CharacterSlot& c = state.characters[s];
        if (!c.in_use || !c.is_tower || !c.alive || !c.has_hit_points) continue;
        const bool king = state.king_slot[c.side & 1] == s;
        const int32_t at = 6 + 3 * (c.side & 1) + (king ? 2 : (c.x > ARENA_W / 2 ? 1 : 0));
        const int32_t share = std::max(0, std::min(1000, head[at]));
        const int32_t hp = static_cast<int32_t>(static_cast<int64_t>(c.hp.maximum) * share / 1000);
        c.hp.hit_points = std::min(c.hp.hit_points, share > 0 ? std::max(1, hp) : 0);
        ctx.sync_slot_to_views(static_cast<int16_t>(s));
    }

    int32_t made = 0;
    for (int32_t i = 0; i < count; ++i) {
        const int32_t* u = units + 7 * i;
        if (u[0] < 0 || u[0] >= static_cast<int32_t>(tables_->units.size())) continue;
        const int16_t s = ctx.create_character(u[0], u[1] & 1, u[2], u[3], 11, -1, -1, u[5] == 0);
        if (s < 0) continue;
        CharacterSlot& c = state.characters[s];
        if (c.has_hit_points) {
            const int32_t share = std::max(1, std::min(1000, u[4]));
            c.hp.hit_points = std::max(1, static_cast<int32_t>(static_cast<int64_t>(c.hp.maximum) * share / 1000));
            ctx.sync_slot_to_views(s);
        }
        ctx.holder_add_registered(KIND_CHARACTER, s);
        ctx.start_character(s);
        ctx.sync_slot_to_views(s);
        ++made;
    }
    ctx.holder_cleanup();
    return made;
}
