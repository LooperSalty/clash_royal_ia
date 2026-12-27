
extern "C" CRSIM_V2_API int32_t crsim_v2_battle_live_set(CrSimV2Battle* battle, const int32_t* head, const int32_t* units, int32_t count) {
    if (!battle || !head || (count > 0 && !units)) return -1;
    std::lock_guard<std::mutex> lock(battle->api_mutex);
    if (!battle->state.has_match) return -1;
    return battle->engine->live_set(battle->state, head, units, count);
}
