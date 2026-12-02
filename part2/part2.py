required_p1 = ["train", "validation", "test", "X", "user_ids", "movie_ids", "catalogue",
               "train_seen", "final_seen", "validation_truth", "test_truth",
               "ranking_metrics_at_k", "recommendation_titles", "popular_all", "final_results"]
missing_p1 = [name for name in required_p1 if name not in globals()]
assert not missing_p1, f"Run Part 1 cells first: {missing_p1}"


def p2_user_similarity(X_train, shrinkage=0.0):#X-train is sparse matrix
    #If shrinkage is greater than zero, this reduces similarity scores
    binary = X_train.tocsr().astype(np.float32).copy()  # users x movies
    binary.data[:] = 1.0  # positive interaction become 1
    overlaps = (binary @ binary.T).tocsr()  # shared liked movies per user pair
    norms = np.sqrt(np.asarray(binary.sum(axis=1)).ravel())  # ||X_u||

    # Compute sparse cosine for every stored user pair.
    for u in range(binary.shape[0]):
        start, end = overlaps.indptr[u], overlaps.indptr[u + 1]
        neighbors = overlaps.indices[start:end]
        counts = overlaps.data[start:end].copy()
        denom = norms[u] * norms[neighbors]
        sims = np.divide(counts, denom, out=np.zeros_like(counts), where=denom > 0)
        if shrinkage > 0:
            sims *= counts / (counts + float(shrinkage))
        overlaps.data[start:end] = sims

    overlaps.setdiag(0)  # user cannot be own neighbour
    overlaps.eliminate_zeros()
    return overlaps
def p2_user_knn_weights(similarity, k=20):##similarity matrix comes from
    #user similarity function
    # it Keeps at most k nonzero neighbours per row; return CSR weights.
    if k < 1: raise ValueError("k must be positive")
    S = similarity.tocsr()
    rows, cols, vals = [], [], []
    for u in range(S.shape[0]):
        start, end = S.indptr[u], S.indptr[u + 1]
        ids = S.indices[start:end]
        scores = S.data[start:end]
        eligible = (ids != u) & (scores > 0)
        ids, scores = ids[eligible], scores[eligible]
        order = np.lexsort((ids, -scores))[:k]
        rows.extend([u] * len(order))
        cols.extend(ids[order].tolist())
        vals.extend(scores[order].tolist())
    return csr_matrix((np.asarray(vals, dtype=np.float32), (rows, cols)), shape=S.shape)#user-user weight
#print(p2_user_knn_weights(similarity, k=20))


def p2_user_scores(X_train, k=20, shrinkage=0, similarity=None):
   ## X_train takes sparse matrx like user similarity dunction.
    if similarity is None:
        similarity = p2_user_similarity(X_train, shrinkage=shrinkage)
    weights = p2_user_knn_weights(similarity, k=20)
    scores = (weights @ X_train).toarray().astype(np.float32)
    assert scores.shape == X_train.shape
    return scores


#p2_user_scores(X_train, k=20, shrinkage=0, similarity=similarity)


#p2_user_scores(X_train, k=20, shrinkage=0, similarity=None)


def p2_recommend(user_id, scores, users_idx, movies_idx, seen, popular_counts, n=10):
    
    user_pos = users_idx.get_indexer([user_id])[0]
    row = scores[user_pos].copy() if user_pos >= 0 else np.zeros(len(movies_idx), dtype=np.float32)
    row = np.asarray(row, dtype=np.float32).ravel()
    item_positions = movies_idx.get_indexer(list(seen.get(user_id, set())))
    row[item_positions[item_positions >= 0]] = -np.inf
    order = np.lexsort((movies_idx.to_numpy(), -np.asarray(popular_counts), -row))
    top = order[np.isfinite(row[order])][:n]
    return list(movies_idx[top])


def p2_evaluate(scores, users_idx, movies_idx, seen, truth, popular_counts, k=10):
    ## we Reuse Part 1 ranking_metrics_at_k and return metrics plus per-user NDCG
    precisions, recalls, ndcgs, all_recs = [], [], [], set()
    per_user = {}
    for user, relevant in truth.items():
        recs = p2_recommend(user, scores, users_idx, movies_idx, seen, popular_counts, n=k)
        assert len(recs) == k and len(set(recs)) == k
        assert not set(recs).intersection(seen.get(user, set()))
        p, r, ndcg = ranking_metrics_at_k(recs, relevant, k=k)  # YOUR Part 1 function
        precisions.append(p); recalls.append(r); ndcgs.append(ndcg)
        per_user[user] = (ndcg, recs)
        all_recs.update(recs)
    assert precisions, "No eligible users"
    metrics = {"Users":len(truth), "Precision@10":float(np.mean(precisions)),
               "Recall@10":float(np.mean(recalls)), "NDCG@10":float(np.mean(ndcgs)),
               "Coverage":len(all_recs)/len(movies_idx)}
    return metrics, per_user


#### Testing function


def p2_fit_mf(fit_ratings, users_idx, movies_idx, factors=16, reg=0.03,
              epochs=3, lr=0.025, seed=2026):
    rng = np.random.default_rng(seed) #Creates reproducible random numbers.
    u = users_idx.get_indexer(fit_ratings["user_id"]) #Stores matrix row positions for users.
    i = movies_idx.get_indexer(fit_ratings["movie_id"])#Stores matrix column positions for movies.
   # Selects ratings whose users and movies exist in the model indices.
    keep = (u>=0) & (i>=0)
    #Removes invalid user and movie positions.
    u, i = u[keep], i[keep]
    #Converts observed ratings into binary training labels.
    y = (fit_ratings.loc[keep, "rating"].to_numpy()>=POSITIVE_THRESOLD).astype(np.float32)
    n_users, n_movies = len(users_idx), len(movies_idx)
    # user latent-factor matrix using small random values.
    P = rng.normal(0,0.07,(n_users,factors)).astype(np.float32)
    #Initializes the movie latent-factor matrix using small random values.
    Q = rng.normal(0,0.07,(n_movies,factors)).astype(np.float32)
    #Initializes user and movie biases to zero.
    bu, bi = np.zeros(n_users,dtype=np.float32), np.zeros(n_movies,dtype=np.float32)
    #nitializes the global bias from the log-odds of positive observed ratings.
    mu = float(np.log(np.clip(y.mean(),1e-4,1-1e-4)/(1-np.clip(y.mean(),1e-4,1-1e-4))))
    #Creates an array of training-example positions.
    indices = np.arange(len(u))
    for epoch in range(epochs):
        #Randomizes the training-example order for each epoch.
        rng.shuffle(indices)
        for batch in np.array_split(indices, max(1,int(np.ceil(len(u)/4096)))):
            #	Extracts user positions, movie positions,
            #and binary labels for the current batch.
            uu, ii, yy = u[batch], i[batch], y[batch]
            pu, qi = P[uu].copy(), Q[ii].copy()
            #Calculates the raw predicted scores and limits them to the range −20 to 20.
            logits = np.clip(mu + bu[uu] + bi[ii] + np.sum(pu*qi,axis=1), -20,20)
            #Calculates the prediction error used for
            #binary cross-entropy gradient updates.
            error = 1/(1+np.exp(-logits)) - yy  # BCE gradient w.r.t. logit
            #Updates the user, movie latent factors using gradients and regularization.
            #
            np.add.at(P, uu, -lr*(error[:,None]*qi + reg*pu))
            np.add.at(Q, ii, -lr*(error[:,None]*pu + reg*qi))
            #Updates the user,movie biases.
            np.add.at(bu, uu, -lr*(error + reg*bu[uu]))
            np.add.at(bi, ii, -lr*(error + reg*bi[ii]))

    #Returns the predicted raw preference-score matrix for 
    #all users and movies.
    return (P @ Q.T + bu[:,None] + bi[None,:] + mu).astype(np.float32)


#### test the function


def p2_content_scores(X_train, movies_meta, movies_idx, year_weight=0.3, idf=False):
    
    meta = movies_meta.drop_duplicates("movie_id").set_index("movie_id").reindex(movies_idx)
   #Converts movie genre labels into a numerical binary feature matrix.
    genres = meta["genres"].fillna("").str.get_dummies(sep="|").to_numpy(dtype=np.float32, copy=True)
   #Extracts movie titles and replaces missing titles with empty strings
    titles = meta["title"].fillna("")
    #Extracts release years from movie titles and converts them into numbers
    years = pd.to_numeric(titles.str.extract(r"\((\d{4})\)")[0], errors="coerce")
   #Converts release years into decade categories such as 1990 and 2000
   #
    decades = ((years.fillna(1900).astype(int)//10)*10).astype(str)
    #Creates a binary feature matrix representing each movie's release decade
    decade_vec = pd.get_dummies(decades).to_numpy(dtype=np.float32)
    if idf:#Checks whether genre-frequency weighting should be applied
        #Counts how many movies belong to each genre while avoiding zero denominators
        genre_freq = np.maximum(genres.sum(axis=0),1)
        #Gives less common genres higher weights when IDF is enabled.
        genres *= np.log1p(len(movies_idx)/genre_freq)[None,:]
    F = np.concatenate([genres, year_weight*decade_vec], axis=1)
    #Normalizes each movie's feature vector to unit length when its norm is nonzero
    F /= np.maximum(np.linalg.norm(F,axis=1,keepdims=True),1e-12)
    profiles = (X_train @ F).astype(np.float32)
    profiles /= np.maximum(np.linalg.norm(profiles,axis=1,keepdims=True),1e-12)
    #Calculates content-similarity scores between every user profile and every movie.
    scores = profiles @ F.T
    
    return scores.astype(np.float32)
FAST_TUTORIAL = False
TUNING_USERS = 200 
P2_SEED = 2026

selected_keys = list(validation_truth)
if FAST_TUTORIAL:
    selected_keys = selected_keys[:min(TUNING_USERS,len(selected_keys))]
p2_val_truth = {u: validation_truth[u] for u in selected_keys}

p2_pop_train = popular_all.reindex(movie_ids, fill_value=0).to_numpy()
print("Validation users evaluated:", len(p2_val_truth), "/", len(validation_truth))
assert len(p2_val_truth)>0


p2_tuning = []
for shrinkage in [0, 20]:
    sim_for_shrinkage = p2_user_similarity(X, shrinkage=shrinkage)
    for k in [20, 50, 100]:
        score = p2_user_scores(X, k=k, shrinkage=shrinkage, similarity=sim_for_shrinkage)
        met, _ = p2_evaluate(score, user_ids, movie_ids, train_seen, p2_val_truth, p2_pop_train)
        p2_tuning.append({"Model":"User-kNN", "Params":f"k={k},shrink={shrinkage}",
                          "k":k,"shrink":shrinkage,"factors":np.nan,"reg":np.nan,
                          "year_weight":np.nan,"idf":np.nan, **met})
        print("User-kNN:", k, shrinkage, "NDCG@10:", round(met["NDCG@10"],4))
    del sim_for_shrinkage  # delete current User×User matrix after three k values


user_knn_tuning = pd.DataFrame(p2_tuning).round(4)

display(user_knn_tuning[
        ["Model", "Params", "Precision@10",
         "Recall@10", "NDCG@10", "Coverage"]])

# Identify the highest validation NDCG@10
best_user_knn = user_knn_tuning.sort_values(["NDCG@10", "Precision@10"],
    ascending=False).iloc[0]

print("Best User-kNN configuration:")
print("Parameters:", best_user_knn["Params"])
print("Validation NDCG@10:", best_user_knn["NDCG@10"])

assert len(user_knn_tuning) == 6


for factors in [8, 16, 24]:
    for reg in [0.02, 0.10]:
        score = p2_fit_mf(train, user_ids, movie_ids, factors=factors,
                          reg=reg, epochs=3, seed=P2_SEED)
        met, _ = p2_evaluate(score, user_ids, movie_ids, train_seen, p2_val_truth, p2_pop_train)
        p2_tuning.append({"Model":"MF-SGD", "Params":f"factors={factors},reg={reg}",
                          "k":np.nan,"shrink":np.nan,"factors":factors,"reg":reg,
                          "year_weight":np.nan,"idf":np.nan, **met})
        print("MF-SGD:", factors, reg, "NDCG@10:", round(met["NDCG@10"],4))


# 6 content-based configurations
for year_weight in [0, 0.3, 0.8]:
    for idf in [False, True]:
        score = p2_content_scores(X, movies, movie_ids, year_weight=year_weight, idf=idf)
        met, _ = p2_evaluate(score, user_ids, movie_ids, train_seen, p2_val_truth, p2_pop_train)
        p2_tuning.append({"Model":"Content", "Params":f"decade={year_weight},idf={idf}",
                          "k":np.nan,"shrink":np.nan,"factors":np.nan,"reg":np.nan,
                          "year_weight":year_weight,"idf":idf, **met})
        print("Content:", year_weight, idf, "NDCG@10:", round(met["NDCG@10"],4))


p2_tuning_table = pd.DataFrame(p2_tuning)
p2_tuning_table = p2_tuning_table.sort_values(["Model","NDCG@10","Precision@10"],
                                              ascending=[True,False,False]).reset_index(drop=True)
p2_best = p2_tuning_table.groupby("Model", sort=False).first().reset_index()
display(p2_best[["Model","Params","Precision@10","Recall@10","NDCG@10","Coverage"]].round(4))


def p2_fit_subset_context(fit_data):#get training rating
    pos = fit_data.loc[fit_data["rating"]>=POSITIVE_THRESOLD,["user_id","movie_id"]].drop_duplicates()
    rows = user_ids.get_indexer(pos["user_id"])#covert id into row position
    cols = movie_ids.get_indexer(pos["movie_id"])
    valid = (rows>=0)&(cols>=0)
    mat = csr_matrix((np.ones(np.sum(valid),dtype=np.float32), (rows[valid],cols[valid])),
                     shape=X.shape)
    popall = fit_data.groupby("movie_id").size().reindex(movie_ids,fill_value=0).to_numpy()
    poppos = fit_data.loc[fit_data["rating"]>=POSITIVE_THRESOLD].groupby("movie_id").size().reindex(movie_ids,fill_value=0).to_numpy()
    return mat, popall, poppos
#### for 100, 50, 20


def p2_item_knn_scores(X_train, similarity_name, k):#X_train is sparse matrix

    # we use Part 1 build_knn_weights()
    if similarity_name == "Cosine":
        sim = cosine_similarity(X_train.T).astype(np.float32)
    else:
        counts = np.asarray(X_train.sum(axis=0)).ravel().astype(np.float32)
        inter = (X_train.T @ X_train).toarray().astype(np.float32)
        union = counts[:,None]+counts[None,:]-inter
        sim = np.divide(inter,union,out=np.zeros_like(inter),where=union>0)
    np.fill_diagonal(sim,0)
    W_T = build_knn_weights(sim,k)  # Your original Part 1 function
    return (X_train @ W_T).toarray().astype(np.float32)

def p2_selected_scores(name, fit_data, X_train, popall, poppos, users_idx, movies_idx):

    if name=="Popular-All":
        #Gives every user the same scores based on the total
        #number of ratings each movie received.
        return np.broadcast_to(popall,(len(users_idx),len(movies_idx)))
    if name=="Popular-Positive":
        #Gives every user the same scores based on the number of
        #positive ratings each movie received.
        return np.broadcast_to(poppos,(len(users_idx),len(movies_idx)))
    if name=="Item-kNN":
        #Runs Part 1 Item-kNN model using its selected 
        #similarity measure and neighbourhood size.
        return p2_item_knn_scores(X_train, best_similarity, best_k)
        #Finds the best hyperparameters for the specified 
    #model from your Lecture 4 validation results.
    chosen = p2_best.set_index("Model").loc[name]
    if name=="User-kNN":
    #Runs User-based kNN with the selected k and shrinkage.
        return p2_user_scores(X_train,k=int(chosen["k"]),shrinkage=float(chosen["shrink"]))
    if name=="MF-SGD":
    #Trains Matrix Factorization using the selected number
    #of latent factors and regularization strength.  
        return p2_fit_mf(fit_data,users_idx,movies_idx,factors=int(chosen["factors"]),
                         reg=float(chosen["reg"]),epochs=3,seed=P2_SEED)
    if name=="Content":
    #Generates content-based scores with the selected decade weight and IDF setting
        return p2_content_scores(X_train,movies,movies_idx,
                                  year_weight=float(chosen["year_weight"]),idf=bool(chosen["idf"]))
    #Displays an error if an unsupported model name is supplied.
    raise ValueError("Unknown model "+name)
# Compare all 6 models using 100%, 50%, and 20% training data

# FAST_TUTORIAL=False to report full-validation metrics.
p2_model_names = ["Popular-All","Popular-Positive","Item-kNN","User-kNN","MF-SGD","Content"]
p2_ablation_rows = []
for fraction in [1.0,0.5,0.2]:
    sub = train.sample(frac=fraction,random_state=P2_SEED).copy() if fraction<1 else train
    mat,popall,poppos = p2_fit_subset_context(sub)
    for name in p2_model_names:
        s = p2_selected_scores(name,sub,mat,popall,poppos,user_ids,movie_ids)
        met,_ = p2_evaluate(s,user_ids,movie_ids,train_seen,p2_val_truth,popall)
        p2_ablation_rows.append({"TrainingFraction":fraction,"Model":name,**met})
        #print(f"{int(fraction*100):3}% {name:18} NDCG@10={met['NDCG@10']:.4f}")
p2_ablation = pd.DataFrame(p2_ablation_rows)
display(p2_ablation.pivot(index="TrainingFraction",columns="Model",values="NDCG@10").round(4))
assert len(p2_ablation)==18


### Training the Three Selected Models on Training + Validation Data


# Build final models using Part 1 X_final, final_users, final_seen.
p2_final_pop_all = popular_all_final.reindex(catalogue, fill_value=0).to_numpy()
p2_final_pop_pos = popular_positive_final.reindex(catalogue, fill_value=0).to_numpy()
p2_final_scores = {}
for name in ["User-kNN","MF-SGD","Content"]:
    score = p2_selected_scores(name,train_val,X_final,p2_final_pop_all,p2_final_pop_pos,
                               final_users,catalogue)
    assert score.shape==(len(final_users),len(catalogue)) and np.isfinite(score).all()
    p2_final_scores[name]=score
    print("Final model fitted:",name,score.shape)


###Final Test Evaluation — Comparison of Six Recommendation Models


p2_final_rows = []
p2_per_user_test = {}
for name,score in p2_final_scores.items():
    met,user_details = p2_evaluate(score,final_users,catalogue,final_seen,test_truth,p2_final_pop_all)
    p2_final_rows.append({"Model":name,**met})
    p2_per_user_test[name]=user_details
    print("Test:",name, "NDCG@10:",round(met["NDCG@10"],4))
print("Part 1 baselines + 3 new Part 2 models compared")
p2_new_test = pd.DataFrame(p2_final_rows)
p2_all_test = pd.concat([final_results,p2_new_test],ignore_index=True)
display(p2_all_test.round(4))
assert len(p2_new_test)==3 and len(p2_all_test)==6


### Collecting Per-User Test Results for Part 1 Baseline Models


p2_baseline_test_scores = {
    "Popular-All": np.broadcast_to(p2_final_pop_all, X_final.shape),
    "Popular-Positive": np.broadcast_to(p2_final_pop_pos, X_final.shape),
    "Item-kNN": (X_final @ W_final_T).toarray().astype(np.float32),
}
for name, score in p2_baseline_test_scores.items():
    met, details = p2_evaluate(score,final_users,catalogue,final_seen,test_truth,p2_final_pop_all)
    p2_per_user_test[name] = details
    print(f"Part 1 baseline per-user record: {name}, {len(details)} test users")
assert len(p2_per_user_test)==6


# Compare two newly selected models on exactly the same test users.
model_A, model_B = "User-kNN", "MF-SGD"
p2_common_users = sorted(set(p2_per_user_test[model_A]) & set(p2_per_user_test[model_B]))
differences = np.array([p2_per_user_test[model_A][u][0] - p2_per_user_test[model_B][u][0]
                        for u in p2_common_users], dtype=float)
rng = np.random.default_rng(P2_SEED)
bootstrap = np.array([rng.choice(differences,size=len(differences),replace=True).mean()
                      for _ in range(1000)])
lo,hi=np.quantile(bootstrap,[0.025,0.975])
print(f"Paired mean NDCG@10 ({model_A}-{model_B}) = {differences.mean():.4f}")
print(f"95% bootstrap CI = [{lo:.4f}, {hi:.4f}] | n = {len(differences)}")
assert len(differences)>0 and np.isfinite(bootstrap).all()


# Paired uncertainty for each NEW model vs the SAME Part 1 Item-kNN baseline
p2_ci_rows = []
for name in ["User-kNN", "MF-SGD", "Content"]:
    reference = "Item-kNN"
    common = sorted(set(p2_per_user_test[name]) & set(p2_per_user_test[reference]))
    difference = np.array([p2_per_user_test[name][u][0] - p2_per_user_test[reference][u][0]
                           for u in common], dtype=np.float64)
    assert len(difference) > 0
    gen = np.random.default_rng(P2_SEED)
    averages = np.array([gen.choice(difference, size=len(difference), replace=True).mean()
                         for _ in range(1000)])
    lower, upper = np.quantile(averages, [0.025, 0.975])
    p2_ci_rows.append({"Model":name,"Reference":reference,"Users":len(common),
                       "Mean_Delta_NDCG@10":difference.mean(),"CI_low":lower,"CI_high":upper})
p2_ci_table = pd.DataFrame(p2_ci_rows)
display(p2_ci_table.round(4))
print("Three paired comparisons with 95% intervals")


# Group evaluation reuses the original Part 1 ranking_metrics_at_k.
p2_user_counts = train_val.groupby("user_id").size()
p2_activity_median = p2_user_counts.median()
p2_popularity_counts = train_val.groupby("movie_id").size().reindex(catalogue,fill_value=0)
p2_popularity_median = p2_popularity_counts.median()
p2_tail = set(p2_popularity_counts[p2_popularity_counts <= p2_popularity_median].index)
p2_head = set(catalogue) - p2_tail
p2_group_rows = []
for model,user_details in p2_per_user_test.items():
    for group, members in [
        ("Low activity", {u for u in test_truth if p2_user_counts.get(u,0)<=p2_activity_median}),
        ("High activity",{u for u in test_truth if p2_user_counts.get(u,0)>p2_activity_median}),
    ]:
        vals=[ranking_metrics_at_k(user_details[u][1],test_truth[u])[2] for u in members if u in user_details]
        if vals: p2_group_rows.append({"Model":model,"Dimension":"User activity","Group":group,
                                       "Users":len(vals),"NDCG@10":np.mean(vals)})
    for group, item_set in [("Popular items",p2_head),("Long-tail items",p2_tail)]:
        vals=[ranking_metrics_at_k(user_details[u][1],relevant & item_set)[2]
              for u,relevant in test_truth.items() if relevant & item_set]
        if vals: p2_group_rows.append({"Model":model,"Dimension":"Item popularity","Group":group,
                                       "Users":len(vals),"NDCG@10":np.mean(vals)})
p2_disagg = pd.DataFrame(p2_group_rows)
print("Two required disaggregation dimensions computed")
display(p2_disagg.round(4).head())
assert set(p2_disagg["Dimension"])=={"User activity","Item popularity"}


## Validation of Disaggregated Analysis Results


print("Dimensions:", p2_disagg["Dimension"].unique().tolist())
print("Groups:", p2_disagg["Group"].unique().tolist())
print(p2_disagg[["Model","Dimension","Group","Users","NDCG@10"]].head(8).round(4).to_string(index=False))


from pathlib import Path
P2_OUTPUT_DIR = Path("part2_results")
P2_OUTPUT_DIR.mkdir(exist_ok=True)
p2_tuning_table.to_csv(P2_OUTPUT_DIR/"validation_tuning_INTERNAL.csv",index=False)
p2_ablation.to_csv(P2_OUTPUT_DIR/"sparsity_INTERNAL.csv",index=False)
p2_all_test.to_csv(P2_OUTPUT_DIR/"test_comparison_INTERNAL.csv",index=False)
p2_disagg.to_csv(P2_OUTPUT_DIR/"groups_INTERNAL.csv",index=False)
print("Saving the result files:", [p.name for p in P2_OUTPUT_DIR.glob("*.csv")])


p2_ci_table.to_csv(P2_OUTPUT_DIR / "paired_CI_INTERNAL.csv", index=False)
print("Paired CI saved")


assert len(p2_tuning_table)==18  # 6 settings each for three models
assert len(p2_new_test)==3
assert len(p2_ablation)==18  # 6 models x 3 sparsity levels
for col in ["Precision@10","Recall@10","NDCG@10","Coverage"]:
    assert p2_all_test[col].between(0,1).all()
assert set(p2_final_scores)=={"User-kNN","MF-SGD","Content"}
print("Part 2  completed")


