p3_base_model = "Item-kNN"
p3_seed = 2026 #makes bootstrap results reproducible
p3_top_k = 10 
p3_pool_size = 100  #Selects 100 candidate movies before MMR
p3_lambdas = [0.00, 0.25, 0.50, 0.65, 0.75, 0.90, 1.00]
#Tests different relevance–diversity balances
p3_accuracy_floor = 0.95 #Allows at most a 5% relative NDCG
#decrease when selecting lambda


def p3_genre_vectors(movies_meta, movie_index):
    aligned = (movies_meta.drop_duplicates("movie_id")
               .set_index("movie_id").reindex(movie_index))
    genre_table = aligned["genres"].fillna("").str.get_dummies(sep="|")
    genre_names = genre_table.columns.tolist()
    binary = genre_table.to_numpy(dtype=np.float32, copy=True)
    norms = np.linalg.norm(binary, axis=1, keepdims=True)
    unit = np.divide(binary, norms, out=np.zeros_like(binary), where=norms > 0)
    per_movie_count = binary.sum(axis=1, keepdims=True)
    shares = np.divide(binary, per_movie_count,
                       out=np.zeros_like(binary), where=per_movie_count > 0)
    return genre_names, binary, unit, shares

p3_genre_names, p3_genre_binary, p3_genre_unit, p3_genre_shares = p3_genre_vectors(movies, catalogue)
print("Genres:", len(p3_genre_names), p3_genre_names)
print("Genre matrix (movies × genres):", p3_genre_binary.shape)


def p3_user_genre_profiles(interaction_matrix, movie_genre_shares):
    # user-genre preference
    totals = np.asarray(interaction_matrix @ movie_genre_shares, dtype=np.float32)
    #sum of genre for each user
    row_sums = totals.sum(axis=1, keepdims=True)
    return np.divide(totals, row_sums, out=np.zeros_like(totals), where=row_sums > 0)
# User genre preference matrix
p3_validation_profiles = p3_user_genre_profiles(X, p3_genre_shares)
p3_test_profiles = p3_user_genre_profiles(X_final, p3_genre_shares)
print("Validation profiles:", p3_validation_profiles.shape)
print("Test profiles:", p3_test_profiles.shape)


def p3_prepare_candidates(scores, users_idx, movies_idx, seen, truth,
                          pop_counts, profiles, genre_unit, pool_size=100):
    user_ids_numeric = users_idx.get_indexer(list(truth.keys()))
    movie_numbers = movies_idx.to_numpy()
    pop_counts = np.asarray(pop_counts).ravel()
    contexts = {}
    for user, user_pos in zip(truth, user_ids_numeric):
        if user_pos >= 0:
            row = np.array(scores[user_pos], dtype=np.float64, copy=True).ravel()
            preference = profiles[user_pos].copy()
        else:
            # Cold-start user: fall back to popularity as in the Part 2 recommender.
            row = np.asarray(pop_counts, dtype=np.float64).copy()
            preference = np.zeros(profiles.shape[1], dtype=np.float32)
        rated_positions = movies_idx.get_indexer(list(seen.get(user, set())))
        rated_positions = rated_positions[rated_positions >= 0]
        row[rated_positions] = -np.inf
        ranked = np.lexsort((movie_numbers, -pop_counts, -row))
        valid = ranked[np.isfinite(row[ranked])]
        picks = valid[:pool_size]
        if len(picks) < p3_top_k:
            raise ValueError(f"User {user}: fewer than {p3_top_k} unseen candidates")
        relevance = row[picks]
        span = float(np.ptp(relevance))
        normalized = ((relevance - relevance.min()) / span if span > 1e-12
                      else np.zeros_like(relevance))
        item_vecs = genre_unit[picks]
        cosine = np.clip(item_vecs @ item_vecs.T, 0.0, 1.0).astype(np.float32)
        contexts[user] = {
            "positions": picks, "relevance": normalized,
            "similarity": cosine, "genre_profile": preference
        }
    return contexts
def p3_mmr_from_pool(context, lam=0.75, k=10):
    if not 0 <= lam <= 1:
        raise ValueError("lambda must be between 0 and 1")
    relevance = context["relevance"]
    similarity = context["similarity"]
    n = len(relevance)
    if n < k:
        raise ValueError("Not enough candidates")
    if lam == 1.0:
        return np.arange(k, dtype=np.int32)  # identical base ranking
    chosen = []
    chosen_mask = np.zeros(n, dtype=bool)
    maximum_similarity = np.zeros(n, dtype=np.float64)
    for step in range(k):
        if step == 0:
            # Without a previous choice, select the most relevant film first.
            objective = relevance.copy()
        else:
            objective = lam * relevance - (1.0 - lam) * maximum_similarity
        objective[chosen_mask] = -np.inf
        next_local = int(np.argmax(objective))
        chosen.append(next_local)
        chosen_mask[next_local] = True
        maximum_similarity = np.maximum(maximum_similarity, similarity[:, next_local])
    return np.asarray(chosen, dtype=np.int32)


#### check genre diveristy higher means it recommend more diverse genres
def p3_intralist_diversity(pool_similarity, selected_local):
    if len(selected_local) < 2:
        return 0.0
    sim = pool_similarity[np.ix_(selected_local, selected_local)]
    pair_values = sim[np.triu_indices(len(selected_local), k=1)]
    return float(np.mean(1.0 - pair_values))


#how closely the genres of recommended
#movies match a user's historical genre preferences.
def p3_calibration_error(user_profile, recommended_genre_shares):
    p = np.asarray(user_profile, dtype=np.float64).ravel()
    q = np.asarray(recommended_genre_shares, dtype=np.float64).mean(axis=0)
    if p.sum() <= 0 or q.sum() <= 0:
        return float("nan")
    p, q = p / p.sum(), q / q.sum()
    middle = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl_pm = np.where(p > 0, p * np.log(p / middle), 0.0).sum()
        kl_qm = np.where(q > 0, q * np.log(q / middle), 0.0).sum()
    return float(np.clip((0.5 * kl_pm + 0.5 * kl_qm) / np.log(2), 0, 1))
#Gini coefficient from movie recommendation counts to measure
#how unequally movies receive exposure across the catalogue lower values indicate more equal exposure.
def p3_gini(exposure_counts):
    values = np.sort(np.asarray(exposure_counts, dtype=np.float64).ravel())
    n = len(values)
    if n == 0 or values.sum() <= 0:
        return 0.0
    return float((n + 1.0 - 2.0 * np.cumsum(values).sum() / values.sum()) / n)
p3_val_base_scores = p2_item_knn_scores(X, best_similarity, best_k)
p3_val_popularity = popular_all.reindex(catalogue, fill_value=0).to_numpy()

p3_val_contexts = p3_prepare_candidates(
    p3_val_base_scores, user_ids, catalogue,
    train_seen, validation_truth, p3_val_popularity,
    p3_validation_profiles, p3_genre_unit, pool_size=p3_pool_size
)

print("Validation users:", len(p3_val_contexts), "of", len(validation_truth))

def p3_evaluate_sweep(contexts, lambdas, truth, movies_idx, genre_shares, k=10):

    rows, details = [], {}
    for lam in lambdas:
        lam = float(lam)
        all_precision, all_recall, all_ndcg = [], [], []
        all_ild, all_calibration = [], []
        exposure = np.zeros(len(movies_idx), dtype=np.int64)
        per_user = {}
        for user, context in contexts.items():
            selected_local = p3_mmr_from_pool(context, lam, k=k)
            selected_global = context["positions"][selected_local]
            recommendations = list(movies_idx[selected_global])
            p, r, ndcg = ranking_metrics_at_k(recommendations, truth[user], k=k)
            ild = p3_intralist_diversity(context["similarity"], selected_local)
            calibration = p3_calibration_error(
                context["genre_profile"], genre_shares[selected_global]
            )
            np.add.at(exposure, selected_global, 1)
            all_precision.append(p)
            all_recall.append(r)
            all_ndcg.append(ndcg)
            all_ild.append(ild)
            if np.isfinite(calibration):
                all_calibration.append(calibration)
            per_user[user] = {"NDCG@10":float(ndcg), "recs":recommendations,
                              "ILD":float(ild), "Calibration":calibration}
        rows.append({"Lambda":lam, "Users":len(contexts),
                     "Precision@10":float(np.mean(all_precision)),
                     "Recall@10":float(np.mean(all_recall)),
                     "NDCG@10":float(np.mean(all_ndcg)),
                     "IntraListDiversity":float(np.mean(all_ild)),
                     "Coverage":float(np.count_nonzero(exposure)/len(movies_idx)),
                     "Gini":p3_gini(exposure),
                     "CalibrationError":float(np.mean(all_calibration)) if all_calibration else np.nan,
                     "CalibrationUsers":len(all_calibration)})
        details[lam] = per_user
        print(f"lambda={lam:.2f} | NDCG@10={rows[-1]['NDCG@10']:.4f} | "
              f"ILD={rows[-1]['IntraListDiversity']:.4f} | Gini={rows[-1]['Gini']:.4f}")
    result = pd.DataFrame(rows)
    
    return result, details


p3_validation_table, p3_validation_details = p3_evaluate_sweep(
    p3_val_contexts,p3_lambdas,validation_truth,
    catalogue,p3_genre_shares,k=p3_top_k)

display(p3_validation_table.round(4))


p3_baseline_val = p3_validation_table.loc[
    np.isclose(p3_validation_table["Lambda"], 1.0), "NDCG@10"].iloc[0]
p3_eligible = p3_validation_table.loc[
    (p3_validation_table["Lambda"] < 1.0) &
    (p3_validation_table["NDCG@10"] >= p3_accuracy_floor * p3_baseline_val)]
if not p3_eligible.empty:
    p3_chosen_row = p3_eligible.sort_values(
        ["IntraListDiversity", "NDCG@10"], ascending=[False, False]).iloc[0]
else:
    p3_chosen_row = p3_validation_table.loc[p3_validation_table["Lambda"] < 1.0
    ].sort_values(["NDCG@10", "IntraListDiversity"], ascending=False).iloc[0]
    print("NOTE: No intervention lambda met the 5% accuracy budget; discuss this trade-off.")
p3_chosen_lambda = float(p3_chosen_row["Lambda"])
print("Chosen lambda (validation only):", p3_chosen_lambda)
print("Baseline validation NDCG@10:", round(float(p3_baseline_val), 4))
display(p3_validation_table.round(4))


from pathlib import Path
p3_output_dir = Path("part3_results")
p3_output_dir.mkdir(exist_ok=True)

p3_plot_table = p3_validation_table.sort_values("IntraListDiversity")
plt.figure(figsize=(9, 6))
plt.plot(p3_plot_table["IntraListDiversity"], p3_plot_table["NDCG@10"],
         marker="o", linewidth=2)
for _, r in p3_plot_table.iterrows():
    plt.annotate(f"λ={r['Lambda']:.2f}",
                 (r["IntraListDiversity"], r["NDCG@10"]),
                 xytext=(5, 6), textcoords="offset points", fontsize=9)
plt.scatter([p3_chosen_row["IntraListDiversity"]],
            [p3_chosen_row["NDCG@10"]], s=100, marker="*",
            label=f"Chosen λ={p3_chosen_lambda:.2f}")
plt.xlabel("Intra-list diversity — mean genre cosine distance (higher is better)")
plt.ylabel("Validation NDCG@10 (higher is better)")
plt.title("Part 3 Track A: Accuracy–Diversity Frontier (Validation)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(p3_output_dir / "validation_accuracy_diversity_frontier.png", dpi=180)
plt.close()  # Figure already saved; Agg cannot open a plot window

# Additional trade-off plot: exposure concentration and calibration.
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(p3_validation_table["Lambda"], p3_validation_table["Gini"], marker="o")
axes[0].set(xlabel="MMR lambda", ylabel="Gini (lower = more equal)", title="Exposure inequality")
axes[1].plot(p3_validation_table["Lambda"], p3_validation_table["CalibrationError"], marker="o")
axes[1].set(xlabel="MMR lambda", ylabel="Normalized JSD (lower = better)", title="Genre calibration")
for ax in axes: ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(p3_output_dir / "validation_gini_calibration.png", dpi=180)
plt.close()  # Figure already saved; Agg cannot open a plot window


p3_test_base_scores = p2_baseline_test_scores[p3_base_model]
p3_test_popularity = popular_all_final.reindex(catalogue, fill_value=0).to_numpy()
p3_test_contexts = p3_prepare_candidates(
    p3_test_base_scores, final_users, catalogue, final_seen, test_truth,
    p3_test_popularity, p3_test_profiles, p3_genre_unit, pool_size=p3_pool_size
)
print("Test users:", len(p3_test_contexts), "of", len(test_truth))
assert set(p3_test_contexts) == set(test_truth)

p3_test_lambdas = sorted(set([1.0, p3_chosen_lambda]))
p3_test_table, p3_test_details = p3_evaluate_sweep(
    p3_test_contexts, p3_test_lambdas, test_truth,
    catalogue, p3_genre_shares, k=p3_top_k
)
p3_test_table["Method"] = p3_test_table["Lambda"].map(
    lambda x: "Item-kNN baseline (λ=1)" if x == 1.0 else f"MMR (λ={x:.2f})"
)
display(p3_test_table[["Method", "Users", "Precision@10", "Recall@10", "NDCG@10",
                       "IntraListDiversity", "Coverage", "Gini", "CalibrationError",
                       "CalibrationUsers"]].round(4))

# Ensure our λ=1 recommendation rule is identical to your original Part 2 Item-kNN.
p3_saved_item_ndcg = float(p2_all_test.loc[p2_all_test["Model"].str.startswith("Item-kNN"), "NDCG@10"].iloc[0])
p3_computed_item_ndcg = float(p3_test_table.loc[p3_test_table["Lambda"] == 1.0, "NDCG@10"].iloc[0])
print("Part 2 saved Item-kNN NDCG@10:", p3_saved_item_ndcg)
print("Part 3 λ=1 Item-kNN NDCG@10:", p3_computed_item_ndcg)
assert abs(p3_saved_item_ndcg - p3_computed_item_ndcg) < 1e-8, "Baseline mismatch — check scoring or filtering"


def p3_paired_bootstrap(new_per_user, baseline_per_user, seed=2026, n_boot=1000):
    common = sorted(set(new_per_user) & set(baseline_per_user))
    if not common:
        raise ValueError("No users in common")
    delta = np.array([new_per_user[u]["NDCG@10"] - baseline_per_user[u]["NDCG@10"]
                      for u in common], dtype=np.float64)
    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        bootstrap_means[b] = rng.choice(delta, size=len(delta), replace=True).mean()
    lo, hi = np.quantile(bootstrap_means, [0.025, 0.975])
    return {"Users":len(common), "MeanDeltaNDCG@10":float(delta.mean()),
            "CI95_Low":float(lo), "CI95_High":float(hi), "BootstrapSamples":n_boot}

p3_bootstrap = p3_paired_bootstrap(p3_test_details[p3_chosen_lambda], p3_test_details[1.0], seed=p3_seed)
print("MMR minus Item-kNN baseline: paired NDCG@10 difference")
display(pd.DataFrame([p3_bootstrap]).round(5))


p3_validation_table.to_csv(p3_output_dir / "validation_mmr_sweep_INTERNAL.csv", index=False)
p3_test_table.to_csv(p3_output_dir / "test_mmr_vs_baseline_INTERNAL.csv", index=False)
pd.DataFrame([p3_bootstrap]).to_csv(p3_output_dir / "test_paired_ci_INTERNAL.csv", index=False)
# The original notebook exported p3_examples without defining it.
# Build illustrative recommendation lists for three test users using
# results already computed above. No model function or metric is changed.
p3_title_map = movies.set_index("movie_id")["title"].to_dict()
p3_genres_map = movies.set_index("movie_id")["genres"].to_dict()
p3_example_users = list(p3_test_details[1.0])[:3]
p3_example_rows = []
for p3_example_user in p3_example_users:
    for p3_example_model, p3_example_lambda in (
        ("Item-kNN baseline", 1.0),
        (f"MMR (lambda={p3_chosen_lambda:.2f})", p3_chosen_lambda),
    ):
        p3_example_recs = p3_test_details[p3_example_lambda][p3_example_user]["recs"]
        for p3_example_rank, p3_example_movie in enumerate(p3_example_recs, start=1):
            p3_example_rows.append({
                "UserID": p3_example_user,
                "Model": p3_example_model,
                "Rank": p3_example_rank,
                "MovieID": p3_example_movie,
                "Title": p3_title_map.get(p3_example_movie, ""),
                "Genres": p3_genres_map.get(p3_example_movie, ""),
            })
p3_examples = pd.DataFrame(
    p3_example_rows,
    columns=["UserID", "Model", "Rank", "MovieID", "Title", "Genres"],
)
print("Example recommendation rows:", len(p3_examples))
p3_examples.to_csv(p3_output_dir / "example_titles_INTERNAL.csv", index=False)
print("Part 3 files:")
for path in sorted(p3_output_dir.iterdir()):
    print(" -", path.name)

# Final consistency: outputs have no missing mandatory metrics and all chosen users match.
assert len(p3_validation_table) == len(p3_lambdas)
assert len(p3_test_table) in (1, 2)  # if chosen lambda=1, baseline and intervention coincide
for table in [p3_validation_table, p3_test_table]:
    for col in ["NDCG@10", "Precision@10", "Recall@10", "IntraListDiversity", "Coverage", "Gini"]:
        assert table[col].notna().all(), f"Missing {col} values"
        assert table[col].between(-1e-6, 1+1e-6).all(), f"Unexpected {col} values"
    assert (table["Users"] > 0).all()

