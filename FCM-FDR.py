import numpy as np
from numpy import where
from sklearn import datasets
from sklearn.datasets import make_classification, make_blobs
import sklearn.cluster as sc
from sklearn.manifold import TSNE
from sklearn.metrics import pair_confusion_matrix, fowlkes_mallows_score, adjusted_mutual_info_score
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
import matplotlib.pylab as plt
import heapq
import random
from sklearn import metrics
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from numpy import *
import time
from scipy.spatial.distance import pdist
from scipy.spatial.distance import squareform
import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics
# from calcACC import calcACC
# from hungarian import Hungarian
import random
import numpy as np
from matplotlib import pyplot as plt
from sklearn.datasets import make_classification
import numpy as np
from numpy import where
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score
from sklearn.metrics import cluster
from sklearn.metrics import silhouette_score
from sklearn.metrics import davies_bouldin_score
from scipy.optimize import linear_sum_assignment
from sklearn import datasets
from sklearn.datasets import make_classification, make_blobs
import sklearn.cluster as sc
from sklearn.manifold import TSNE
from sklearn.metrics import pair_confusion_matrix, fowlkes_mallows_score
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
import matplotlib.pylab as plt
import heapq
from sklearn import metrics
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from numpy import *
import time
from scipy.spatial.distance import pdist
from scipy.spatial.distance import squareform
import matplotlib.pyplot as plt
from sklearn import metrics
import time
from sklearn.metrics import calinski_harabasz_score
import matplotlib.pyplot as plt
from pylab import *  # 支持中文
import numpy as np
from numpy import where
from sklearn import datasets
from sklearn.datasets import make_classification, make_blobs
import sklearn.cluster as sc
from sklearn.manifold import TSNE
from sklearn.metrics import fowlkes_mallows_score, pair_confusion_matrix
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
import matplotlib.pylab as plt
from numpy import *
from sklearn import metrics
import time
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from scipy.spatial.distance import pdist
from scipy.spatial.distance import squareform
import numpy as np
from numpy import where
from sklearn import datasets
from sklearn.datasets import make_classification, make_blobs
import sklearn.cluster as sc
from sklearn.manifold import TSNE
from sklearn.metrics import pair_confusion_matrix, fowlkes_mallows_score
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
import matplotlib.pylab as plt
import heapq
from sklearn import metrics
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from numpy import *
import time
from scipy.spatial.distance import pdist
from scipy.spatial.distance import squareform
import matplotlib.pyplot as plt

old_time = time.time()


def plotResult(label, X):
    X = PCA(n_components=2).fit_transform(X)

    y_kmeans = np.array(label)

    # plt.figure(figsize=(12, 6))
    plt.figure()

    # plt.subplot(121)
    # plt.scatter(X[:, 0], X[:, 1], s=5)
    # plt.title("未聚类前的数据分布")
    for cluster in np.unique(label):
        # 获取此群集的示例的行索引
        row_ix = where(label == cluster)
        # 创建这些样本的散布
        if cluster == 1:
            c = "y"
        elif cluster == 2:
            c = "g"
        elif cluster == 3:
            c = "r"
        # elif cluster == 4:
        #     c = "r"
        else:
            c = "b"
        plt.scatter(X[row_ix, 0], X[row_ix, 1], s=3, c=c)
    # plt.subplot(122)
    # plt.scatter(X[:, 0], X[:, 1], c=['#9FA8DA'], s=5)
    # plt.scatter(centroids[:, 0], centroids[:, 1], c='red', s=100, alpha=0.5)
    # plt.title("K-DGHC")
    # plt.tight_layout()
    plt.show()


def calculate_purity(true_labels, predicted_labels):
    # 将标签转换为 numpy 数组以方便计算
    true_labels = np.array(true_labels)
    predicted_labels = np.array(predicted_labels)

    # 找出所有可能的标签
    unique_labels = np.unique(true_labels)

    # 初始化一个列表来存储每个簇的最大正确标签数量
    max_counts_per_cluster = []

    # 遍历每个簇
    for cluster_label in np.unique(predicted_labels):
        # 获取当前簇的所有数据点
        cluster_elements = true_labels[predicted_labels == cluster_label]
        # 计算当前簇中每个标签的数量
        label_counts = np.bincount(cluster_elements)
        # 找出数量最多的标签
        most_common_label = label_counts.argmax()
        # 记录数量最多的标签的数量
        max_counts_per_cluster.append(label_counts[most_common_label])

    # 计算纯度：所有簇中数量最多的标签的数量之和除以数据点的总数
    purity = np.sum(max_counts_per_cluster) / len(true_labels)

    return purity


def min_func(a, b):
    if a >= b:
        return b
    else:
        return a


def max_func(a, b):
    if a >= b:
        return a
    else:
        return b


# 相似度矩阵
def R_Matrix(X, A):
    N, D = np.shape(X)
    Relation_Matrix = np.zeros([N, N])

    for i in range(N):
        for j in range(N):
            if len((where(X[i] > X[j]))[0]) > ((len((where(X[i] > X[j]))[0]) + len(
                    where((X[i] < X[j]))[0])) * A):  # 去除某些特征属性上呈现相同的情况，若满足条件一半属性优于，则满足关系
                Relation_Matrix[i, j] = 1  # 横为下X，竖为上X
    # print(Relation_Matrix)
    return Relation_Matrix


def Sim_Matrix(X, A):
    N, C = np.shape(X)
    Rmatrix = R_Matrix(X, A)
    Smatrix = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            intersection = np.intersect1d(Rmatrix[i, :], Rmatrix[:, j])
            union = np.union1d(Rmatrix[i, :], Rmatrix[:, j])
            Smatrix[i, j] = len(intersection) / len(union)
            # print(Smatrix[i, j])
    return Smatrix


def acc1(y_true, y_pred):
    y_true = y_true.astype(np.int64)
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    ind = linear_sum_assignment(w.max() - w)
    ind = np.array(ind).T
    return sum([w[i, j] for i, j in ind]) * 1.0 / y_pred.size


def FCM_getClass(U):
    return np.argmax(U, axis=-1)


def euclDistance(vector1, vector2):
    return sqrt(sum(power(vector2 - vector1, 2)))  # 求这两个矩阵的距离，vector1、2均为矩阵


def Upper_Lower_Operators(X, xi, ci, R_Matrix, membership_matrix):  # 模糊粗糙度
    upper = 0
    lower = 1
    for y in range(len(X)):
        upper_new = min_func(R_Matrix[xi][y], membership_matrix[y][ci])
        if upper_new > upper:
            upper = upper_new

        lower_new = max_func(1 - (R_Matrix[xi][y]), membership_matrix[y][ci])
        if lower_new < lower:
            lower = lower_new
    return upper / (lower + 0.01)


def FCM_getCenters(U, X, m):  # 簇中心的更新 算法中是用于初始化簇中心
    N, D = np.shape(X)
    N, C = np.shape(U)

    um = U ** m

    tile_X = np.tile(np.expand_dims(X, 1), [1, C, 1])
    tile_um = np.tile(np.expand_dims(um, -1), [1, 1, D])
    temp = tile_X * tile_um

    new_C = np.sum(temp, axis=0) / np.expand_dims(np.sum(um, axis=0), axis=-1)

    return new_C


def initCentroids(dataSet, k):  # 随机选取k个元素
    rng = np.random.RandomState(seed=0)
    numSamples, dim = dataSet.shape  # 矩阵的行数、列数
    centroids = zeros((k, dim))
    for i in range(k):
        index = int(rng.uniform(0, numSamples))  # 随机产生一个浮点数，然后将其转化为int型
        centroids[i, :] = dataSet[index, :]
    return centroids

def initCentroids1(dataSet, k):   #随机选取k个元素
	numSamples, dim = dataSet.shape   #矩阵的行数、列数
	centroids = zeros((k, dim))
	for i in range(k):
		index = int(random.uniform(0, numSamples))  #随机产生一个浮点数，然后将其转化为int型
		centroids[i, :] = dataSet[index, :]
	return centroids


def kernel(X, n_centers, centroids, sigma):  # x1,x2为输入空间
    m, n = X.shape[0], n_centers  # 获取行数
    dist_matrix = np.zeros((m, n), dtype=float)  # 全零核矩阵
    for i in range(m):
        for j in range(n):
            dist_matrix[i][j] = np.sum((X[i] - centroids[j]) ** 2)  # 向量差的平方和
    return np.exp(-0.5 / sigma ** 2 * dist_matrix)


def FCM_dist(X, Centers):
    N, D = np.shape(X)
    C, D = np.shape(Centers)

    tile_x = np.tile(np.expand_dims(X, 1), [1, C, 1])
    tile_centers = np.tile(np.expand_dims(Centers, axis=0), [N, 1, 1])

    dist = np.sum((tile_x - tile_centers) ** 2, axis=-1)

    return np.sqrt(dist)


def FCM_getU(X, Centers, m):  # 隶属度矩阵更新
    N, D = np.shape(X)
    C, D = np.shape(Centers)

    temp = FCM_dist(X, Centers) ** float(2 / (m - 1))
    tile_temp = np.tile(np.expand_dims(temp, 1), [1, C, 1])
    epsilon = np.finfo(float).eps
    denominator_ = np.expand_dims(temp, -1) / (tile_temp + epsilon)
    denominator_[tile_temp == 0] = epsilon
    return 1 / (np.sum(denominator_, axis=-1))


def min_FDR(X, U, centroids, Smatrix, n_centers, m, max_iter, theta):
    N, D = np.shape(X)  # N为数据集对象数量，D为对象维度

    for i in range(max_iter):
        U_old = U.copy()
        clusterAssment = mat(zeros((N, 1)))  # 得到一个N*2的零矩阵
        for j in range(N):  # range
            ul_list = []
            for g in range(n_centers):
                ul_list.append(Upper_Lower_Operators(X, j, g, Smatrix, U))
            minIndex = ul_list.index(min(ul_list))
            clusterAssment[j] = minIndex
        for j in range(n_centers):
            # clusterAssment[:,0].A==j是找出矩阵clusterAssment中第一列元素中等于j的行的下标，返回的是一个以array的列表，第一个array为等于j的下标
            pointsInCluster = X[nonzero(clusterAssment[:, 0].A == j)[0]]  # 将dataSet矩阵中相对应的样本提取出来
            if len(pointsInCluster) != 0:
                centroids[j, :] = mean(pointsInCluster, axis=0)  # 计算标注为j的所有样本的平均值

        U = FCM_getU(X, centroids, m)
        if np.linalg.norm(U - U_old) < theta:  # 求收敛的FDR-变化小于阈值
            # if flag_2 == True and i == 0:
            #    flag_3 = True
            # print("np.linalg.norm(U-U_old):",np.linalg.norm(U-U_old))
            # print("FDR-old_FDR:", FDR-old_FDR)
            # flag_1 = True
            break

    return centroids, U


def fcm_objective_function(X, U, centroids, m):
    """
    计算FCM的目标函数。

    参数:
    X -- 数据点的矩阵，每行是一个数据点。
    U -- 隶属度矩阵，每行对应于一个数据点，每列对应于一个簇。
    centroids -- 簇中心的矩阵，每行是一个簇的中心点。
    m -- 模糊系数，大于1。

    返回:
    目标函数的值。
    """
    if m <= 1:
        raise ValueError("模糊系数 m 必须大于1")

    n, c = U.shape  # n是数据点的数量，c是簇的数量
    #print(U)
    dij = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)  # 计算所有数据点与所有簇中心的距离
    objective_value = np.sum(U ** m * dij ** 2)  # 计算目标函数值

    return objective_value


def FCM_1(X, U, n_centers, m, max_iter, theta):
    global FCM
    global centroids
    for i in range(50):
        # print(i)
        U_old = U.copy()
        centroids = FCM_getCenters(U, X, m)
        U = FCM_getU(X, centroids, m)
        FCM = fcm_objective_function(X, U, centroids, m)
        FCM = round(FCM, 8)
        if np.linalg.norm(U - U_old) < 0.1:
            break

    return centroids, U, FCM


def FCM_2(X, U, FCM_old, centroids, n_centers, m, max_iter):

    global FCM
    for i in range(50):
        #print(i)
        centroids = FCM_getCenters(U, X, m)
        U = FCM_getU(X, centroids, m)
        FCM = fcm_objective_function(X, U, centroids, m)
        FCM = round(FCM, 8)
        #print(FCM)
        if FCM <= FCM_old:
            break
        if np.isnan(FCM):
            print("目标函数值为 NaN，停止迭代。")
            break

    return centroids, U, FCM


def min_FCM(X, U, flag_1, centroids, Smatrix, n_centers, m, max_iter, theta):
    N, D = np.shape(X)  # N为数据集对象数量，D为对象维度
    FCM = fcm_objective_function(X, U, centroids, m)
    flag_2 = False
    flag_3 = False
    for i in range(max_iter):
        # U_old = U.copy()
        centroids_old = centroids.copy()
        old_FCM = FCM.copy()
        clusterAssment = mat(zeros((N, 1)))  # 得到一个N*2的零矩阵
        for j in range(N):  # range
            ul_list = []
            for g in range(n_centers):
                ul_list.append(Upper_Lower_Operators(X, j, g, Smatrix, U))
            minIndex = ul_list.index(min(ul_list))
            clusterAssment[j] = minIndex
        for j in range(n_centers):
            # clusterAssment[:,0].A==j是找出矩阵clusterAssment中第一列元素中等于j的行的下标，返回的是一个以array的列表，第一个array为等于j的下标
            pointsInCluster = X[nonzero(clusterAssment[:, 0].A == j)[0]]  # 将dataSet矩阵中相对应的样本提取出来
            if len(pointsInCluster) != 0:
                centroids[j, :] = mean(pointsInCluster, axis=0)  # 计算标注为j的所有样本的平均值

        U = FCM_getU(X, centroids, m)
        FCM = fcm_objective_function(X, U, centroids, m)

        if abs(FCM - old_FCM) < theta:  # 求收敛的FCM-变化小于阈值
            if flag_1 == True and i == 0:
                # print("np.linalg.norm(centroids - centroids_old):", np.linalg.norm(centroids - centroids_old))
                # print("FCM-old_FCM:", FCM-old_FCM)
                flag_3 = True
            flag_2 = True
            break

    return centroids, U, flag_2, flag_3


def mixed_FCM_FDR(X, A, p, n_centers, m=2, max_iter=100, theta=1e-5):
    flag = True
    i = 1
    theta = 1e-5

    # 随机初始化关系矩阵
    # N, D=np.shape(X)
    # rng = np.random.RandomState(seed=0)
    # U = rng.uniform(size=(N, n_centers))  # U为关系矩阵,维度:N×n_centers,N个样本点与n_centers个聚类中心的关系
    # centroids = FCM_getCenters(U, X, m)


    centroids = initCentroids(X, n_centers)  # 在样本集中随机选取k个样本点作为初始质心
    U = kernel(X, n_centers, centroids, p)
    # U = FCM_getU(X, centroids, m)
    # 保证每行和为1
    U = U / (np.sum(U, axis=1, keepdims=True))

    #print(U)
    Smatrix = Sim_Matrix(X, A)

    FCM_centroids, FCM_U, FCM = FCM_1(X, U, n_centers, m, max_iter, theta)
    #print(f"FCM隶属度矩阵:{FCM_U}，FCM簇中心矩阵:{FCM_centroids}")

    FRD_centroids, FDR_U = min_FDR(X, FCM_U, FCM_centroids, Smatrix, n_centers, m, max_iter, theta)
    #print(f"FRD隶属度矩阵:{FDR_U}，FRD簇中心矩阵:{FRD_centroids}")
    while flag:

        FCM_old = FCM.copy()
        FCM_centroids, FCM_U, FCM = FCM_2(X, FDR_U, FCM_old, FRD_centroids, n_centers, m, max_iter)
        #print(f"FCM隶属度矩阵:{FCM_U}，FCM簇中心矩阵:{FCM_centroids}")


        if np.isnan(FCM):
            print("目标函数值为 NaN，停止迭代。")
            break

        FDR_U_old = FDR_U.copy()
        FRD_centroids, FDR_U = min_FDR(X, FCM_U, FCM_centroids, Smatrix, n_centers, m, max_iter, theta)
        #print(f"FRD隶属度矩阵:{FDR_U}，FRD簇中心矩阵:{FRD_centroids}")
        #print(np.linalg.norm(FDR_U - FDR_U_old))
        if np.linalg.norm(FDR_U - FDR_U_old) < 0.0001:
            flag = False
            break

        i = i + 1
        if i == 30:
            break

    return FDR_U, i


if __name__ == "__main__":
    old_time = time.time()
    file_name = "SouthGermanCredit"
    with open(file_name + ".txt", "r", encoding="utf-8") as f:
        liness = f.read().splitlines()
    lines = [line.split(",")[:-1] for line in liness]
    X = np.array(lines).astype(np.float32)
    result = [line.split(",")[np.shape(X)[1]:] for line in liness]
    y = []
    for i in range(len(result)):
        y.append(int(result[i][0]))  # float or in 随数据类型改变

    y = np.array(y)
    X = MinMaxScaler().fit_transform(X)  # 最大最小归一化

    classes = len(np.unique(y))
    print("聚类簇的个数为", classes)
    print("聚类对象个数为", np.shape(X)[0])
    print("聚类的属性个数为", np.shape(X)[1])


    a = 0.4
    best_acc = 0.5
    best_FDR = 0
    best_FCM = 0
    best_k = -1
    N, D = np.shape(X)  # N为数据集对象数量，D为对象维度

    Acc_matrix = np.zeros((5, 50))
    print("Acc_matrix")
    print(Acc_matrix)
    for i in range(5):
        a = a + 0.1
        p = 0
        # if abs(D * a - D) < 1:
        #    break
        for j in range(50):
            #if sum(R_Matrix(X, a)) == 0:
            #    continue
            p = p + 0.1
            U, k = mixed_FCM_FDR(X, a, p, n_centers=classes, m=2, max_iter=100, theta=1e-5)
            label = FCM_getClass(U)
            label = np.array(label)
            acc = acc1(y, label)  # 聚类精度，取值范围0到1，值越大效果越好
            print(f"参数a:{a}和参数p:{p}下的acc：{acc}\n"
                  f"以及逐步迭代次数为：{k}")
            Acc_matrix[i][j] = acc
            if acc == best_acc:
                print(f"最佳acc：{acc}下的：参数a:{a}和参数p:{p}\n"
                      f"以及逐步迭代次数为：{k}")

            if best_acc < acc:
                best_acc = acc
                best_k = k

    print("Acc_matrix")
    print(Acc_matrix)

    print("best_acc:", best_acc)
    print("对应best_acc下的逐步迭代次数为:", best_k)

    # ARI = adjusted_rand_score(y, label)
    # NMI = normalized_mutual_info_score(y, label)
    # Purity = calculate_purity(y, label)
    # FMI = fowlkes_mallows_score(y, label)
    # SC = silhouette_score(X, label)
    # DBI = davies_bouldin_score(X, label)
    # CHI = calinski_harabasz_score(X, label)
    # print("p:", '{:.4f}'.format(p), "a:", '{:.4f}'.format(a), "acc=", '{:.4f}'.format(acc))
    # print("ARI:", '{:.4f}'.format(ARI))
    # print("NMI:", '{:.4f}'.format(NMI))
    # print("Purity:", '{:.4f}'.format(Purity))
    # print("FMI:", '{:.4f}'.format(FMI))
    # print("SC:", '{:.4f}'.format(SC))
    # print("DBI:", '{:.4f}'.format(DBI))
    # print("CHI:", '{:.4f}'.format(CHI))
    # print("对应best_acc下的逐步迭代次数为:", k)

    current_time = time.time()
    print("运行时间为" + str((current_time - old_time) / 60) + "min")


    matrix1 = Acc_matrix[0, :]  # 第1个1x50的矩阵
    matrix2 = Acc_matrix[1, :]  # 第2个1x50的矩阵
    matrix3 = Acc_matrix[2, :]  # 第3个1x50的矩阵
    matrix4 = Acc_matrix[3, :]  # 第4个1x50的矩阵
    matrix5 = Acc_matrix[4, :]  # 第5个1x50的矩阵

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # 假设你有三维数据
    x1 = [0.5 for x in range(50)]
    x2 = [0.6 for x in range(50)]
    x3 = [0.7 for x in range(50)]
    x4 = [0.8 for x in range(50)]
    x5 = [0.9 for x in range(50)]
    y = [x * 0.1 + 0.1 for x in range(50)]

    ax.scatter(x1, y, matrix1)
    ax.scatter(x2, y, matrix2)
    ax.scatter(x3, y, matrix3)
    ax.scatter(x4, y, matrix4)
    ax.scatter(x5, y, matrix5)

    ax.view_init(elev=30, azim=-75)

    # 设置图表标题和坐标轴标签
    ax.set_title(file_name)
    ax.set_xlabel('Parameter α')
    ax.set_ylabel('Parameter σ')
    ax.set_zlabel('Acc')

    # 显示图形
    plt.show()




"""
file_name = "QCM-3"
    with open(file_name + ".txt", "r", encoding="utf-8") as f:
        liness = f.read().splitlines()
    lines = [line.split(",")[:-1] for line in liness]
    result = [line.split(",")[10:] for line in liness]
    X = np.array(lines).astype(np.float32)
    y = []
    for i in range(len(result)):
        y.append(int(result[i][0]))  # float or in 随数据类型改变

    tsne = TSNE(n_components=2, method="exact", metric="euclidean", random_state=0)  # Tsne可视化降维到2维
    tsne.fit_transform(X)
    X = tsne.embedding_

    for cluster in np.unique(label):
        # 获取此群集的示例的行索引
        row_ix = where(label == cluster)
        # 创建这些样本的散布
        if cluster == 1:
            c = "y"
        elif cluster == 2:
            c = "g"
        elif cluster == 3:
            c = "r"
        #elif cluster == 4:
           # c = "c"
        #elif cluster == 5:
           # c = "m"  # 紫
        else:
            c = "b"
        plt.scatter(X[row_ix, 0], X[row_ix, 1], s=3, c=c)

    plt.show()
"""
"""
if __name__=="__main__":
	old_time = time.time()
	数据获取：数据的二维矩阵X【n】【m】 n：数据列 m：属性列
	初始聚类：(FCM得到)初始隶属矩阵矩阵Belong_new[i][k]+初始簇中心C_mid_point[k]=?+簇划分flag[n]=?
	什么作为二维空间的横轴纵轴？

while (abs(Belong_new-Belong_old)< 0.00001)
	for i in range(n)：
		for j in range(m):
			模块化：ADG(x[i])=
			模块化：ADGS(x[i],x[j])
			for k=1 in range(K):
				模块化：高斯核函数计算 到簇Ci的隶属度 U(C[k],x[j])
				模块化：上下近似算子 ADGS_UP(C[k],x[i]) and ADGS_DOWN(C[k],x[i])
				模块化：AFDPR_matrix(x[i],C[k])=ADGS_UP(C[k],x[i])/ADGS_DOWN(C[k],x[i])
				if k = 1 :
					AFDPR = AFDPR(x[i],C[k])
					flag[i]=C[k]
				if k > 2 :
					if AFDRP(x[i],C[k] > AFDPR :
						AFDPR = AFDPR(x[i],C[k])
						flag[i]=[k]
	for k in range(K):
		num=0
		sum=0
		for i in range(n):
			if flag[i]==k
				sum=
				num++
	C_MID_POINT[K]=sum/num
	for i in range(n):
		for k in range(K)
			Belong_old[][]=Belong_new[][]
			模块化：利用FCM算法进行Belong_old[i][k]矩阵更新得到Belong_new[][]

"""

"""
def R_Matrix(X,A):
    N, D = np.shape(X)
    Relation_Matrix = np.zeros([N, N])
    for i in range(N):
        for j in range(N):
            if len((where(X[i]>=X[j]))[0])>(D*A):   #代入自适应参数A  若满足条件一半属性优于，则满足关系
                Relation_Matrix[i, j] = 1  # 横为下X，竖为上X
    return Relation_Matrix
"""
