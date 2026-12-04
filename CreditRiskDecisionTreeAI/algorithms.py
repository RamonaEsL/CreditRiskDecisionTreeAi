# Algorithm 1: Rule-Based Decision Tree
def decision_tree_rules(row):
    saving = row["Saving accounts"]
    checking = row["Checking account"]
    amount = row["Credit amount"]
    duration = row["Duration"]

    # First branch: checking account category.
    if checking == "little":
        if saving == "little":
            return "bad"
        elif duration >= 24:
            return "bad"
        else:
            return "good"

    # Other checking account categories.
    else:
        if duration >= 24:
            if amount >= 5000:
                return "bad"
            elif duration >= 36 and saving == "little":
                return "bad"
            else:
                return "good"
        else:
            if amount >= 5000 and saving == "little":
                return "bad"
            else:
                return "good"


# Algorithm 2: Weighted Risk Scoring System
def weighted_rules(row):
    saving_points = {
        "little": 2,
        "moderate": 1,
        "quite rich": 0,
        "rich": 0,
        "unknown": 1
    }

    checking_points = {
        "little": 3,
        "moderate": 1,
        "rich": 0,
        "unknown": 1
    }

    score = saving_points[row["Saving accounts"]]
    score += checking_points[row["Checking account"]]

    # Credit amount points.
    if row["Credit amount"] >= 5000:
        score += 2
    elif row["Credit amount"] >= 2500:
        score += 1

    # Duration points.
    if row["Duration"] >= 36:
        score += 2
    elif row["Duration"] >= 24:
        score += 1

    # Final classification rule.
    if score >= 5:
        return "bad"

    return "good"
