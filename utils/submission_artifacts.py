"""Trust anchors for submission sidecars and the reviewed deployment default."""

# Mirrors the previously approved Tuned XGBoost identity. Review changes to
# this release record with the model pins, code and original CSV.
RELEASE_APPROVAL = {
    "name": "Tuned XGBoost",
    "version": "bundled-v1",
    "metadata_sha256": "f230e0f96d5e790eb0fa175755a7326d33cd2a7722363fe45bd0c994625b5a37",
    "artifact_sha256": "2a22708879d01ac187bcbb165f334bd6804a84e6f33ed990dae94912d29e92c6",
    "dataset_fingerprint": "72ab37801ae60a59aebe14fab8d9f95d495f08a6f7d8a9969b636cd4b336f1b8",
}

METADATA_SHA256 = {
    "baseline_decision_tree.json": "72ccc1ea676f4919aa8cea1640eb7cba6cde788d9cb9205ae8ea327881e15527",
    "tuned_decision_tree.json": "c12e97a907fdd4730ebb020a8f344f7c4e3121bc6634c9e52b93face687cf716",
    "baseline_random_forest.json": "a3c910829c9e176886a462e82d5cf00144a18900658ca94fa08642adf55139d0",
    "tuned_random_forest.json": "92a69ba2f0e0c1deeb41b39af1b27a897f9437de51f4e02b5fe12a814e0dcbbf",
    "gaussian_nb_all.json": "5430bf7c18252e0c165162cc85f837ad4fba1bcde3ccf4fd22bbcb880e519868",
    "gaussian_nb_selected.json": "50165f43606eea6d804fa8eaae885230564ccbc31a57ea3acd03520abcd5c600",
    "gaussian_nb_all_baseline.json": "70ce71b2e025b22371dc8c509869414a55cef2dc135324cd01a74a1b14249894",
    "gaussian_nb_selected_baseline.json": "d29cb297dd2b396e39fc824dd522e24172a619e554b909ef0feafd3867707715",
    "baseline_svm.json": "e106b231d7329296356ca77341cfa0e8bcaf270697642b9cdead2c0b0a023b86",
    "tuned_svm.json": "a62b96d4ebaa7d2aaa0c6df1309a758aea53c09f07cc8eb0a1b31db09ada461b",
    "baseline_xgboost.json": "c89e957255f9c69dcc271bc122d069c79e8c1bb92cf19399be18a5bb04c8c019",
    "tuned_xgboost.json": "f230e0f96d5e790eb0fa175755a7326d33cd2a7722363fe45bd0c994625b5a37",
    "baseline_gaussian_nb_(fold-local_7_features).json": "3e816c1e9172a32048f169f26dd7c5b4e30b317d9c9ba863924647d93ef61bc7",
    "tuned_gaussian_nb_(fold-local_7_features).json": "02ef8808999d8476fed1d61c346b37bec83ef26b2e0290d990a6eb5542150e70",
}
