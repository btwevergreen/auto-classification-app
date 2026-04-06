#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Решение задач по теме «Методы автоматической классификации».

Что делает программа:
1) делит исходную совокупность объектов на 3 класса по значениям X5;
2) относит новые объекты к классам несколькими способами:
   - метод ближайшего центра класса (евклидово расстояние),
   - метод ближайшего центра класса (манхэттенское расстояние),
   - метод ближайшего соседа (1-NN),
   - метод k ближайших соседей (k=3),
   - метод Махаланобиса до центров классов.

Программа уже содержит данные из Задачи 1 и Задачи 2.
Можно запускать для любого варианта.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


FeatureVector = List[float]


@dataclass
class ObjectRow:
    obj_id: int
    x: FeatureVector
    x5: float
    class_id: int | None = None


@dataclass
class NewObject:
    name: str
    x: FeatureVector


TASKS = {
    1: {
        "train": [
            ObjectRow(1, [8, 5, 6, 1], 10),
            ObjectRow(2, [5, 6, 1, 2], 40),
            ObjectRow(3, [2, 1, 2, 6], 80),
            ObjectRow(4, [7, 4, 8, 1], 20),
            ObjectRow(5, [3, 3, 5, 8], 80),
            ObjectRow(6, [9, 3, 7, 1], 10),
            ObjectRow(7, [6, 8, 2, 5], 50),
            ObjectRow(8, [4, 7, 0, 5], 40),
            ObjectRow(9, [4, 2, 5, 7], 90),
        ],
        "new": [
            NewObject("M1", [6, 6, 0, 3]),
            NewObject("M2", [6, 2, 5, 1]),
            NewObject("M3", [2, 2, 2, 7]),
        ],
    },
    2: {
        "train": [
            ObjectRow(1, [10, 7, 8, 3], 10),
            ObjectRow(2, [7, 8, 3, 4], 40),
            ObjectRow(3, [4, 3, 4, 8], 80),
            ObjectRow(4, [9, 6, 10, 3], 20),
            ObjectRow(5, [5, 5, 7, 10], 80),
            ObjectRow(6, [11, 5, 9, 3], 10),
            ObjectRow(7, [8, 10, 4, 7], 50),
            ObjectRow(8, [6, 9, 2, 7], 40),
            ObjectRow(9, [6, 4, 7, 9], 90),
        ],
        "new": [
            NewObject("M1", [10, 6, 9, 5]),
            NewObject("M2", [6, 6, 6, 11]),
            NewObject("M3", [10, 10, 3, 7]),
        ],
    },
}


def split_x5_to_three_classes(rows: List[ObjectRow]) -> Dict[int, List[float]]:
    """
    Делим объекты на 3 класса по X5.
    Логика: берём отсортированные уникальные значения X5 и разбиваем их на 3 последовательные группы.
    Для учебных примеров это даёт естественные классы:
    низкие, средние и высокие значения X5.
    """
    unique_x5 = sorted({row.x5 for row in rows})
    groups = np.array_split(unique_x5, 3)
    x5_to_class = {}

    for class_id, group in enumerate(groups, start=1):
        for value in group.tolist():
            x5_to_class[value] = class_id

    for row in rows:
        row.class_id = x5_to_class[row.x5]

    return {class_id: group.tolist() for class_id, group in enumerate(groups, start=1)}


def group_by_class(rows: List[ObjectRow]) -> Dict[int, List[ObjectRow]]:
    grouped = defaultdict(list)
    for row in rows:
        if row.class_id is None:
            raise ValueError("Сначала нужно присвоить классы по X5.")
        grouped[row.class_id].append(row)
    return dict(grouped)


def euclidean(a: FeatureVector, b: FeatureVector) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def manhattan(a: FeatureVector, b: FeatureVector) -> float:
    return sum(abs(x - y) for x, y in zip(a, b))


def mean_vector(vectors: List[FeatureVector]) -> np.ndarray:
    return np.mean(np.array(vectors, dtype=float), axis=0)


def covariance_inverse(vectors: List[FeatureVector]) -> np.ndarray:
    arr = np.array(vectors, dtype=float)
    if len(arr) < 2:
        return np.eye(arr.shape[1])
    cov = np.cov(arr, rowvar=False)
    cov = np.atleast_2d(cov)

    # Небольшая регуляризация, чтобы матрица была обратима
    cov = cov + np.eye(cov.shape[0]) * 1e-6
    return np.linalg.pinv(cov)


def mahalanobis_to_centroid(x: FeatureVector, centroid: np.ndarray, inv_cov: np.ndarray) -> float:
    diff = np.array(x, dtype=float) - centroid
    return float(np.sqrt(diff.T @ inv_cov @ diff))


def nearest_centroid_method(grouped: Dict[int, List[ObjectRow]], x: FeatureVector, metric: str = "euclidean") -> Tuple[int, Dict[int, float]]:
    distances = {}
    for class_id, rows in grouped.items():
        centroid = mean_vector([r.x for r in rows]).tolist()
        if metric == "euclidean":
            distances[class_id] = euclidean(x, centroid)
        elif metric == "manhattan":
            distances[class_id] = manhattan(x, centroid)
        else:
            raise ValueError(f"Неизвестная метрика: {metric}")
    best_class = min(distances, key=distances.get)
    return best_class, distances


def nearest_neighbor_method(rows: List[ObjectRow], x: FeatureVector) -> Tuple[int, List[Tuple[int, float, int]]]:
    distances = []
    for row in rows:
        distances.append((row.obj_id, euclidean(x, row.x), row.class_id))
    distances.sort(key=lambda t: t[1])
    best_class = distances[0][2]
    return best_class, distances


def knn_method(rows: List[ObjectRow], x: FeatureVector, k: int = 3) -> Tuple[int, List[Tuple[int, float, int]]]:
    _, distances = nearest_neighbor_method(rows, x)
    nearest_k = distances[:k]
    votes = Counter(class_id for _, _, class_id in nearest_k)
    best_class = sorted(votes.items(), key=lambda item: (-item[1], item[0]))[0][0]
    return best_class, nearest_k


def mahalanobis_method(grouped: Dict[int, List[ObjectRow]], x: FeatureVector) -> Tuple[int, Dict[int, float]]:
    distances = {}
    for class_id, rows in grouped.items():
        vectors = [r.x for r in rows]
        centroid = mean_vector(vectors)
        inv_cov = covariance_inverse(vectors)
        distances[class_id] = mahalanobis_to_centroid(x, centroid, inv_cov)
    best_class = min(distances, key=distances.get)
    return best_class, distances


def print_training_table(rows: List[ObjectRow]) -> None:
    print("Исходная совокупность после разбиения на классы:")
    print("ID | X1 X2 X3 X4 | X5 | Класс")
    print("-" * 34)
    for row in rows:
        xs = " ".join(f"{int(v):>2}" for v in row.x)
        print(f"{row.obj_id:>2} | {xs} | {int(row.x5):>2} | {row.class_id}")
    print()


def print_class_summary(grouped: Dict[int, List[ObjectRow]], x5_groups: Dict[int, List[float]]) -> None:
    print("Классы по X5:")
    for class_id in sorted(grouped):
        ids = [row.obj_id for row in grouped[class_id]]
        x5_values = x5_groups[class_id]
        centroid = mean_vector([row.x for row in grouped[class_id]])
        centroid_str = ", ".join(f"{v:.2f}" for v in centroid)
        print(f"Класс {class_id}: X5 = {x5_values}, объекты = {ids}, центр = ({centroid_str})")
    print()


def classify_and_print(task_no: int) -> None:
    data = TASKS[task_no]
    train = data["train"]
    new_objects = data["new"]

    x5_groups = split_x5_to_three_classes(train)
    grouped = group_by_class(train)

    print("=" * 72)
    print(f"ЗАДАЧА {task_no}")
    print("=" * 72)
    print_training_table(train)
    print_class_summary(grouped, x5_groups)

    for obj in new_objects:
        print(f"Новый объект {obj.name}: X = {obj.x}")

        cls_euclid, dist_euclid = nearest_centroid_method(grouped, obj.x, metric="euclidean")
        cls_manh, dist_manh = nearest_centroid_method(grouped, obj.x, metric="manhattan")
        cls_1nn, nn_dist = nearest_neighbor_method(train, obj.x)
        cls_knn, knn_dist = knn_method(train, obj.x, k=3)
        cls_mah, dist_mah = mahalanobis_method(grouped, obj.x)

        print("  1) Ближайший центр (евклидово расстояние):")
        print("     расстояния =", {k: round(v, 4) for k, v in dist_euclid.items()})
        print(f"     => класс {cls_euclid}")

        print("  2) Ближайший центр (манхэттенское расстояние):")
        print("     расстояния =", {k: round(v, 4) for k, v in dist_manh.items()})
        print(f"     => класс {cls_manh}")

        print("  3) Ближайший сосед (1-NN):")
        print("     ближайший объект =", (nn_dist[0][0], round(nn_dist[0][1], 4), nn_dist[0][2]))
        print(f"     => класс {cls_1nn}")

        print("  4) k ближайших соседей (k=3):")
        print("     3 ближайших =", [(obj_id, round(d, 4), cls) for obj_id, d, cls in knn_dist])
        print(f"     => класс {cls_knn}")

        print("  5) Расстояние Махаланобиса до центров классов:")
        print("     расстояния =", {k: round(v, 4) for k, v in dist_mah.items()})
        print(f"     => класс {cls_mah}")
        print()

    print()


def main() -> None:
    print("Программа по теме «Методы автоматической классификации»")
    print("Доступные варианты: 1, 2")
    print()

    for task_no in (1, 2):
        classify_and_print(task_no)

    print("Готово.")


if __name__ == "__main__":
    main()
