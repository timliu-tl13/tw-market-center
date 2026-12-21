def evaluate_strategy_tier(is_futures, win_rate, payoff_ratio, profit_factor, sharpe, avg_val, total_val, max_dd):
    checks = []
    if is_futures:
        if win_rate >= 48.0:
            checks.append("勝率≥48%")
        if payoff_ratio >= 1.35:
            checks.append("賺賠比≥1.35")
        if profit_factor >= 1.25:
            checks.append("PF≥1.25")
        if sharpe >= 0.45:
            checks.append("夏普≥0.45")
        if avg_val >= 15.0 and (total_val <= 0 or max_dd <= total_val * 0.55):
            checks.append("期望值與MDD達標")
        is_cand = (profit_factor >= 1.25) and (sharpe >= 0.45) and (avg_val >= 15.0)
    else:
        if win_rate >= 52.0:
            checks.append("勝率≥52%")
        if payoff_ratio >= 1.25:
            checks.append("賺賠比≥1.25")
        if profit_factor >= 1.25:
            checks.append("PF≥1.25")
        if sharpe >= 0.50:
            checks.append("夏普≥0.50")
        if avg_val >= 0.25 and (total_val <= 0 or max_dd <= total_val * 0.55):
            checks.append("期望值與MDD達標")
        is_cand = (profit_factor >= 1.25) and (sharpe >= 0.50) and (avg_val >= 0.25)

    score = len(checks)
    if is_cand and score >= 3:
        tier = "candidate"
        passed = True
        label = f"🔍 潛力候補（{score}/5 達標：{'、'.join(checks)}）"
    elif score >= 2:
        tier = "review"
        passed = False
        label = f"🧪 待優化（{score}/5 達標：{'、'.join(checks)}）"
    else:
        tier = "rejected"
        passed = False
        label = f"❌ 淘汰（{score}/5 達標）"

    return passed, tier, score, checks, label
