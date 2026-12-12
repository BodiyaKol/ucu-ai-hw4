import argparse

from run_infer import load_data, make_conversations
from src.data import load_protocol


def main():
    parser = argparse.ArgumentParser(description="Print the rendered prompt for one val row.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--protocol", default="code/configs/protocol.yaml")
    parser.add_argument("--row", type=int, default=0)
    args = parser.parse_args()

    cfg = load_protocol(args.config)
    rows, train_df, seed = load_data("val", args.data_dir, args.protocol)
    row = rows.iloc[[args.row]]
    messages = make_conversations(row, cfg, train_df, seed)[0]

    r = row.iloc[0]
    print(f"id={r['id']} skill={r['skill']} gold={r['answer']} strategy={cfg['strategy']}")
    for m in messages:
        print(f"\n----- {m['role']} -----\n{m['content']}")


if __name__ == "__main__":
    main()
