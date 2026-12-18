# Clustering interpretation

Selected model: K-Means with 8 clusters, fitted on all 53,042 bookings.

| Cluster | Share | Description | Lead time (days) | Nights | ADR | Canceled (after the fact) |
|---|---|---|---|---|---|---|
| 0 | 11.0% | Solo travellers | 76 | 2.9 | 98.6 | 27.9% |
| 1 | 12.0% | Last-minute short stays | 3 | 1.6 | 112.3 | 10.8% |
| 2 | 2.5% | Repeat corporate guests | 13 | 1.9 | 81.7 | 12.6% |
| 3 | 12.5% | Short stays for two, booked early | 82 | 2.2 | 112.6 | 32.4% |
| 4 | 8.4% | Families with children | 91 | 3.5 | 156.6 | 36.4% |
| 5 | 28.8% | Long stays, booked early | 97 | 4.9 | 109.7 | 34.4% |
| 6 | 1.5% | Complimentary stays | 36 | 1.9 | 0.3 | 13.1% |
| 7 | 23.2% | Short stays for two, booked earliest | 98 | 2.5 | 113.5 | 35.7% |

The cancel rate was not used to build or choose the clusters.

## Comparing the algorithms

| Algorithm | Clusters | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---|---|---|---|
| K-Means | 8 | 0.224 | 1.224 | 2048 |
| Agglomerative (Ward) | 9 | 0.218 | 1.255 | 1829 |
| GMM (full) | 7 | 0.156 | 1.757 | 1274 |

All scores use the same 10,000 sampled bookings. K-Means is best on all three. GMM puts 47% of bookings in one cluster.

## Limitations

- Silhouette values near 0.22 mean the groups overlap.
- Clusters 3 and 7 look almost the same in this table.
- The scores for 6 to 9 clusters are close, so the choice of 8 is not strong.
- K-Means with 8 and with 9 clusters tied on total rank. Our rule gives a tie to the smaller number, so 8 was chosen.
- Milestone 1 ranked 6 and 9 as tied. It computed Davies-Bouldin and Calinski-Harabasz on all bookings, while this run scores a 10,000-booking sample, which can reorder close options. The size guard rejected no K-Means setting.
- Agglomerative improved from 8 to 9 clusters on silhouette and Davies-Bouldin. Its Calinski-Harabasz fell slightly, from 1843 to 1829. GMM improved on all three.
- K-Means kept its baseline setting: the search found nothing that ranked higher.
- Agglomerative was fitted on the 10,000 sampled bookings only.
