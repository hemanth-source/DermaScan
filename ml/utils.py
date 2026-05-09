# small helpers (placeholder)
def pretty_print_result(res):
    print("Prediction:")
    print(res['pred_label_name'], res['confidence'])
    print("Malignancy risk:", res['malignancy_risk'])
