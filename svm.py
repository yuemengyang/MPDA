import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.datasets import make_blobs

#2
all_data_path = "E:/ml/all_data_2.csv"
all_label_path = "E:/ml/all_label_2.csv"

all_datas = np.genfromtxt(all_data_path, delimiter=',')
all_labels = np.genfromtxt(
    all_label_path, delimiter=',')

clf = svm.SVC(kernel='linear',C=100,probability=True)
clf.fit(all_datas, all_labels)
coefficients = clf.coef_[0]
print("coefficients: ",coefficients)
b=clf.intercept_[0]
print("b: ",b)

x_min, x_max = all_datas[:, 0].min() - 1, all_datas[:, 0].max() + 1
y_min, y_max = all_datas[:, 1].min() - 1, all_datas[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                     np.arange(y_min, y_max, 0.02))

dec = clf.decision_function(np.c_[xx.ravel(), yy.ravel()])
dec = dec.reshape(xx.shape)

plt.figure(figsize=(10, 8))

plt.contour(xx, yy, dec, levels=[-1, 0, 1], 
            linestyles=['--', '-', '--'], colors='k')

plt.scatter(all_datas[:, 0], all_datas[:, 1], c=all_labels, s=30, cmap=plt.cm.Paired, edgecolors='k')

plt.scatter(clf.support_vectors_[:, 0], clf.support_vectors_[:, 1], 
            s=100, facecolors='none', edgecolors='k', linewidths=1.5)

plt.title('SVM Decision Boundary with Support Vectors')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()