from src.answer import normalize


def score(df, pred_col="pred", gold_col="answer"):
    correct = df[pred_col].map(normalize) == df[gold_col].astype(str).str.strip()
    accuracy = float(correct.mean()) if len(df) else 0.0
    per_skill = correct.groupby(df["skill"]).agg(acc="mean", n="size").sort_values("acc")
    return accuracy, per_skill
