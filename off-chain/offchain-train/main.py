import argparse, json
import datetime
import os
import logging
import time
import copy

import numpy as np
import torch, random

import requests
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, ALL_COMPLETED, FIRST_COMPLETED

from server import *
from client import *
import dataset
import models
import plot

random.seed(666)


def _set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_device(conf):
    if torch.cuda.is_available() and conf.get("use_cuda", True):
        return torch.device("cuda:0")
    return torch.device("cpu")


def _get_collab_probability(global_round, conf):
    start_p = conf.get("collab_prob_start", conf.get("exchange_probability", 0.0))
    max_p = conf.get("collab_prob_max", start_p)
    stride = conf.get("collab_prob_stride", 0.0)
    interval = conf.get("collab_prob_interval", 10)
    if stride <= 0:
        return start_p
    step = global_round // max(1, interval)
    return min(max_p, start_p + step * stride)

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Federated Learning')
    parser.add_argument('-c', '--conf', dest='conf')
    args = parser.parse_args()

    with open(args.conf, 'r') as f:
        conf = json.load(f)
    print(conf)

    seed = int(conf.get("seed", 666))
    _set_random_seed(seed)
    print("Using seed: {}".format(seed))

    device = _get_device(conf)
    print("Using device: {}".format(device))

    #executor = ThreadPoolExecutor(max_workers=conf['k'])

    session = requests.Session()
    org_server = "http://114.212.82.242:8080/"
    upload_local_api = "testupload"
    headers = {'content-type': 'application/json'}

    best_acc = 0.0
    early_stop_patience = int(conf.get("early_stop_patience", 5))
    early_stop_enabled = early_stop_patience > 0
    attack_mode = conf.get("attack", "")
    defense_mode = conf.get("defense", "none")
    is_poison = conf.get("poison", False)
    seed_suffix = ("_seed" + str(seed))
    save_name = conf["dataset"] + "_result_" + ("iid" if conf["iid"] else ("niid" + str(conf["niid_beta"]))) + "_" + (
        "exchange" if conf["exchange"] else "base") + ("_cluster" if conf["cluster"] else "") + ("_prox" if conf.get("prox", False) else "") \
                + ("_poison"+str(conf.get("malicious_ratio", 0.0)) if attack_mode else "_not_poison") + ("_"+defense_mode if is_poison else "") + seed_suffix
    suffix = ("" if conf.get("ablation", "full")=="full" else ("_without_" + conf["ablation"]))
    save_dir = os.path.join("./results", save_name + suffix)
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)

    save_conf = json.dumps(conf)
    f2 = open(os.path.join(save_dir, "conf.json"), 'w')
    f2.write(save_conf)
    f2.close()

    epochs = []
    accuracy = []
    validloss = []

    dataset = dataset.GetDataSet(dataset_name=conf["dataset"], is_iid=conf["iid"], beta=conf["niid_beta"], client_num=conf["client_num"], conf=conf)

    if conf["dataset"] in ["cora", "citeseer"]:
        raise ValueError("Dataset '{}' is graph data. Please run main_for_graph.py with this config.".format(conf["dataset"]))

    server = Server(conf, dataset.test_dataset, device=device)
    acc, loss = server.model_eval()

    epochs.append(0)
    validloss.append(loss)
    accuracy.append(acc)

    clients = []
    print("Create {} clients".format(conf["client_num"]))

    #shard_size = dataset.train_data_size // conf["client_num"] // 2
    shard_size = dataset.train_data_size // conf["client_num"]
    shard_id = np.random.permutation(dataset.train_data_size // shard_size)

    client_datalen = []
    total_len = len(dataset.train_dataset)
    for i in range(conf["client_num"]):
        if conf["iid"] == False:
            subset = torch.utils.data.Subset(dataset.train_dataset, dataset.client_idcs[i])

        else:
            shards = list(range(shard_id[i] * shard_size, shard_id[i] * shard_size + shard_size))
            subset = torch.utils.data.Subset(dataset.train_dataset, shards)

        clients.append(Client(
            conf=conf,
            #train_dataset=torch.utils.data.ConcatDataset([subset, global_subset]),
            train_dataset=subset,
            test_dataset=dataset.test_dataset,
            id=i,
            global_model=server.global_model,
            #device=torch.device("cuda:" + str((i+1) % 4))
            device=device
        ))
        client_datalen.append(len(subset)*1.0)
    client_datalen = np.array(client_datalen)

    print("Start Training...")
    if not early_stop_enabled:
        print("Early stop is disabled because early_stop_patience <= 0")
    client_indices=list(range(conf["client_num"]))

    if conf["exchange"]:
        extractors = []
        for id in client_indices:
            extractors.append(clients[id].extractor)

    best_acc = 0
    bad_count = 0
    start = time.time()

    for e in range(1, conf["global_epochs"] + 1):

        k = random.randint(conf["min_k"], conf["max_k"])
        candidates = random.sample(clients, k)
        round_collab_prob = _get_collab_probability(e, conf)

        if conf["exchange"]:
            for c in candidates:
                similarity_vector = c.extractor.sparsity_similarity_vector(c.extractor.mean_list, extractors)
                c.extractor.similarity_vector = similarity_vector

                p = random.random()
                # c.local_train(server.global_model)
                # if p <= conf["exchange_probability"]:
                if p > round_collab_prob:
                    if conf["cluster"]:
                        c.local_train(server.cluster_models[server.clients_cluster_map[c.client_id]])
                    else:
                        c.local_train(copy.deepcopy(server.global_model))
                        #c.moon_train(server.global_model)

                else:
                    # similarity_vector = c.extractor.sparsity_similarity_vector(c.extractor.mean_list, extractors)
                    # c.extractor.similarity_vector = similarity_vector

                    # exchange_indices = np.argsort(-similarity_vector)[1:(1+random.randint(1, conf["max_collaborative_count"]))]
                    alpha = conf.get("similarity_alpha", 0.7)
                    mu = conf.get("freshness_mu", 0.9)
                    round_threshold = conf.get("local_round_threshold", 2)
                    psi = conf.get("cost_threshold", conf.get("threshold", 1.0))

                    similarity_score = 1.0 / (1.0 + similarity_vector)
                    freshness_score = np.zeros_like(similarity_score)
                    for idx in range(len(similarity_score)):
                        staleness = max(0, c.round - clients[idx].round)
                        freshness_score[idx] = mu ** staleness
                    scores = alpha * similarity_score + (1.0 - alpha) * freshness_score

                    selected_indices = np.argsort(-scores)
                    collaborative_indices = []
                    accum_cost = 0.0
                    for id in selected_indices:
                        if id == c.client_id:
                            continue
                        if abs(clients[id].round - c.round) > round_threshold:
                            continue
                        peer_cost = float(max(c.loss_list[id], 1e-8))
                        if accum_cost + peer_cost > psi:
                            continue
                        if len(collaborative_indices) < conf["max_collaborative_count"]:
                            collaborative_indices.append(id)
                            accum_cost += peer_cost

                    print("exchange map: {} \n vector:{} \n loss list:{}".format(collaborative_indices, similarity_vector, c.loss_list))

                    acc1, _ = c.eval_model()
                    print("Before : client {} valid acc {}".format(c.client_id, acc1))

                    if collaborative_indices:
                        acc2, _ = c.fuse_model_by_teachers([[clients[id].client_id, clients[id].local_model] for id in collaborative_indices])
                        print("After : client {} valid acc {}".format(c.client_id, acc2))
                    else:
                        c.local_train(copy.deepcopy(server.global_model))


            if conf["cluster"]:
                #acc, loss = server.cluster_model_weight_aggregate([(c.client_id, c.local_model, c.extractor.similarity_vector) for c in candidates])

                acc, loss = server.model_weight_aggregate([copy.deepcopy(c.local_model) for c in candidates], client_datalen, total_len, [c.client_id for c in candidates])
                for cluster_id in range(conf["cluster_centers"]):
                    server.cluster_models[cluster_id] = copy.deepcopy(server.global_model)
            else:
                acc, loss = server.model_weight_aggregate([copy.deepcopy(c.local_model) for c in candidates], client_datalen, total_len, [c.client_id for c in candidates])
                #acc, loss = server.best_cluster_model_weight_aggregate(clients, client_datalen, total_len)

        else:
            for c in candidates:
                if conf["cluster"]:
                    c.local_train(server.cluster_models[server.clients_cluster_map[c.client_id]])
                else:
                    c.local_train(server.global_model)

            if conf["cluster"]:
                acc, loss = server.cluster_model_weight_aggregate(
                    [(c.client_id, c.local_model, (c.extractor.similarity_vector if c.extractor is not None else None)) for c in candidates])
            else:
                acc, loss = server.model_weight_aggregate([c.local_model for c in candidates], client_datalen, total_len, [c.client_id for c in candidates])
                #acc, loss = server.best_cluster_model_weight_aggregate(clients, client_datalen, total_len)
        # acc, loss = server.model_eval()
        end = time.time()
        print("Epoch %d, acc: %f, loss: %f, time consume: %f\n" % (e, acc, loss, end-start))

        # if e > 50 and acc > best_acc:
        #     best_acc = acc
        #     torch.save(server.global_model.state_dict(), os.path.join(save_dir, 'global_model.pth'))

        epochs.append(e)
        validloss.append(loss)
        accuracy.append(acc)

        metric_acc_list = []
        for client in candidates:
            acc_i, _ = client.eval_model()
            metric_acc_list.append(float(acc_i))
        avg_val_acc = float(np.mean(metric_acc_list)) if metric_acc_list else float(acc)
        print("Epoch {}, avg client val acc: {}".format(e, avg_val_acc))

        current_global_acc = float(acc)
        if current_global_acc > best_acc:
            best_acc = current_global_acc
            bad_count = 0
        else:
            bad_count += 1

        if early_stop_enabled and bad_count >= early_stop_patience:
            plot.plot(epochs, accuracy, label1="accuracy", dir=save_dir, name=save_name)
            plot.save_array(epochs, accuracy, validloss, dir=save_dir, name=save_name)
            print("Early stop at epoch {}, best global val acc {}".format(e, best_acc))
            break

        if e % 5 == 0 and e > 0:
            plot.plot(epochs, accuracy, label1="accuracy", dir=save_dir, name=save_name)
            plot.save_array(epochs, accuracy, validloss, dir=save_dir, name=save_name)

        # plot.plot_cluster(
        #     [c.extractor.old_all_vectors[np.random.choice(range(c.extractor.old_all_vectors.shape[0]), size=250), :]
        #      for c in candidates], e)

    print("Finish the federated learning, best acc: {}".format(best_acc))

    session.close()