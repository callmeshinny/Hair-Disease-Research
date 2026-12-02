import numpy as np, sys, time
z = np.load(sys.argv[1]); F = z['files']; H = z['H']            # H: (n, 81 crops, 2 flips)
te = np.array([f.startswith('test/') for f in F]); tv = ~te
T, V = H[te], H[tv]; nT, nV = len(T), len(V)
Tf, Vf = T.reshape(nT, -1), V.reshape(nV, -1)
V0, T0 = V[:, 0, 0], T[:, 0, 0]
D = np.zeros((nT, nV), np.uint8); Dplain = np.zeros((nT, nV), np.uint8); t0 = time.time()
for i in range(nT):
    a = np.bitwise_count(Tf[i][:, None] ^ V0[None, :]).min(0)          # crops/mirror of test vs train/val content
    b = np.bitwise_count(Vf ^ T0[i]).min(1)                              # crops/mirror of train/val vs test content
    D[i] = np.minimum(a, b)
    Dplain[i] = np.minimum(np.bitwise_count(V0 ^ T0[i]), np.bitwise_count(V[:, 0, 1] ^ T0[i]))   # content only, +mirror
    if i % 400 == 0: print(i, f'{time.time()-t0:.0f}s', flush=True)
np.savez_compressed(sys.argv[2], D=D, Dplain=Dplain, test=F[te], trainval=F[tv])
print('done', f'{time.time()-t0:.0f}s')
