import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
from sklearn.model_selection import LeaveOneOut

from sklearn.linear_model import LogisticRegression
from sklearn import svm
from sklearn.ensemble import AdaBoostClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from catboost import CatBoostClassifier
import optuna


"""
data file path
label file path
"""
all_data_path = "E:/ml/all_data_2.csv"
all_label_path = "E:/ml/all_label_2.csv"

"""
load data and label from txt
"""
all_datas = np.genfromtxt(all_data_path, delimiter=',')
all_labels = np.genfromtxt(
    all_label_path, delimiter=',')

loo = LeaveOneOut()

def count_greater(list1, list2):
    converted_list = [1 if x > 0.5 else 0 for x in list1]
    right_ret = sum(a  == b for a, b in zip(converted_list, list2))
    print("result: ",converted_list)
    # original_list
    result_origin = [int(arr.item()) for arr in list2]
    print("origin: ",result_origin)
    return right_ret/len(list2)

pred_list1 = []
real_list1 = []
pred_list2 = []
real_list2 = []
pred_list3 = []
real_list3 = []
pred_list4 = []
real_list4 = []
pred_list5 = []
real_list5 = []
pred_list6 = []
real_list6 = []
pred_list7 = []
real_list7 = []
pred_list8 = []
real_list8 = []
pred_list9 = []
real_list9 = []

"""
ml train and test
"""
index = 0
for train_index, test_index in loo.split(all_datas):
    print("conuter: %d" % index)
    index += 1
    datas, test = all_datas[train_index], all_datas[test_index]
    labels, test_labels = all_labels[train_index], all_labels[test_index]

    # Logistic Regression
    clf1 = LogisticRegression(solver='liblinear', penalty='l2',
                              C=0.1, fit_intercept=True, intercept_scaling=1, dual=False)
    clf1.fit(datas, labels)
    pred_list1.append(clf1.predict_proba(test)[::, 1])
    real_list1.append(test_labels)

    # svm
    clf2 = svm.SVC(kernel='linear',C=100, probability=True)
    clf2.fit(datas, labels)
    pred_list2.append(clf2.predict_proba(test)[::, 1])
    real_list2.append(test_labels)

    # AdaBoost
    clf3 = AdaBoostClassifier(algorithm='SAMME', n_estimators=300)
    clf3.fit(datas, labels)
    pred_list3.append(clf3.predict_proba(test)[::, 1])
    real_list3.append(test_labels)

    # ANN
    clf4 = MLPClassifier(max_iter=3000)
    clf4.fit(datas, labels)
    pred_list4.append(clf4.predict_proba(test)[::, 1])
    real_list4.append(test_labels)


    # decision tree
    clf5 = DecisionTreeClassifier(min_samples_leaf=2)
    clf5.fit(datas, labels)
    pred_list5.append(clf5.predict_proba(test)[::, 1])
    real_list5.append(test_labels)

    # GBM
    clf6 = GradientBoostingClassifier()
    clf6.fit(datas, labels)
    pred_list6.append(clf6.predict_proba(test)[::, 1])
    real_list6.append(test_labels)

    # KNN
    clf7 = KNeighborsClassifier(n_neighbors=2)
    clf7.fit(datas, labels)
    pred_list7.append(clf7.predict_proba(test)[::, 1])
    real_list7.append(test_labels)

    # rt
    clf8 = RandomForestClassifier(n_estimators=300, random_state=0)
    clf8.fit(datas, labels)
    pred_list8.append(clf8.predict_proba(test)[::, 1])
    real_list8.append(test_labels)

#     # catboost
    clf9 = CatBoostClassifier(loss_function='Logloss', depth=9, learning_rate=0.06186329480917946,
                              border_count=206, l2_leaf_reg=58, iterations=16, verbose=0)
    clf9.fit(datas, labels)
    pred_list9.append(clf9.predict_proba(test)[::, 1])
    if clf9.predict(test) != test_labels:
        print('test:', test)
        print('test_label:', test_labels)
        print('pred percent:', clf9.predict_proba(test)[::, 1])
        print('pred:', clf9.predict(test))

    real_list9.append(test_labels)

threshold=0.5
print("index: ",index)
ret1=count_greater(pred_list1,real_list1)
ret2=count_greater(pred_list2,real_list2)
ret3=count_greater(pred_list3,real_list3)
ret4=count_greater(pred_list4,real_list4)
ret6=count_greater(pred_list6,real_list6)
ret8=count_greater(pred_list8,real_list8)
ret9=count_greater(pred_list9,real_list9)

print("logistic ret: ",ret1)
print("svm ret: ",ret2)
print("ada boost ret: ",ret3)
print("ann ret: ",ret4)
print("dt ret: ",ret5)
print("gbm ret: ",ret6)
print("knn ret: ",ret7)
print("rt ret: ",ret8)
print("cat boost ret:",ret9)

fpr1, tpr1, _1 = roc_curve(real_list1, pred_list1)
auc1 = roc_auc_score(real_list1, pred_list1)
fpr2, tpr2, _2 = roc_curve(real_list2, pred_list2)
auc2 = roc_auc_score(real_list2, pred_list2)
fpr3, tpr3, _3 = roc_curve(real_list3, pred_list3)
auc3 = roc_auc_score(real_list3, pred_list3)
fpr4, tpr4, _4 = roc_curve(real_list4, pred_list4)
auc4 = roc_auc_score(real_list4, pred_list4)
fpr5, tpr5, _5 = roc_curve(real_list5, pred_list5)
auc5 = roc_auc_score(real_list5, pred_list5)
fpr6, tpr6, _6 = roc_curve(real_list6, pred_list6)
auc6 = roc_auc_score(real_list6, pred_list6)
fpr7, tpr7, _7 = roc_curve(real_list7, pred_list7)
auc7 = roc_auc_score(real_list7, pred_list7)
fpr8, tpr8, _8 = roc_curve(real_list8, pred_list8)
auc8 = roc_auc_score(real_list8, pred_list8)
fpr9, tpr9, _9 = roc_curve(real_list9, pred_list9)
auc9 = roc_auc_score(real_list9, pred_list9)

# draw plt
plt. plot(fpr1, tpr1, label=" AUC:logistic= "+str(auc1))
plt. plot(fpr2, tpr2, label=" AUC:svm= "+str(auc2))
plt. plot(fpr3, tpr3, label=" AUC:ada boost= "+str(auc3))
plt. plot(fpr4, tpr4, label=" AUC:ann= "+str(auc4))
plt. plot(fpr5, tpr5, label=" AUC:dt= "+str(auc5))
plt. plot(fpr6, tpr6, label=" AUC:gbm= "+str(auc6))
plt. plot(fpr7, tpr7, label=" AUC:knn= "+str(auc7))
plt. plot(fpr8, tpr8, label=" AUC:rt= "+str(auc8))
plt. plot(fpr9, tpr9, label=" AUC:cat boost= "+str(auc9))
plt. ylabel(' True Positive Rate ')
plt. xlabel(' False Positive Rate ')
plt. legend(loc=4)
plt. show()
