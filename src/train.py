import os, random, numpy as np, torch
from torch.utils.data import DataLoader, WeightedRandomSampler

def train_model(mode, epochs=EPOCHS):
    close_session()
    if 'driver_load' in globals():
        driver_load.disabled = True
        driver_stop.disabled = True
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    projector = bev if mode == 'bev' else None
    train_ds = JetRacerDataset(train_samples, mode, projector, augment=True)
    val_ds = JetRacerDataset(val_samples, mode, projector, augment=False)
    weights = 1. + 4. * np.abs([s for _,s in train_samples])
    sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=NUM_WORKERS, pin_memory=DEVICE.type=='cuda')
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=DEVICE.type=='cuda')
    model = PilotCNN().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()
    best, history, best_state = float('inf'), [], None
    for epoch in range(1, epochs+1):
        model.train(); total = 0.
        for x,y in train_loader:
            x,y = x.to(DEVICE),y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward(); optimizer.step()
            total += loss.item()*x.size(0)
        scheduler.step()
        model.eval(); val_total = 0.; preds = []
        with torch.no_grad():
            for x,y in val_loader:
                x,y = x.to(DEVICE),y.to(DEVICE)
                p = model(x)
                val_total += criterion(p,y).item()*x.size(0)
                preds.append(p.cpu().numpy())
        tr, va = total/len(train_ds), val_total/len(val_ds)
        history.append(dict(epoch=epoch, train_mse=tr, val_mse=va, pred_std=float(np.concatenate(preds).std())))
        if va < best:
            best = va
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        print('{} | {:02d}/{:02d} | Train {:.5f} | Val {:.5f} | Pred std {:.3f}'.format(mode.upper(),epoch,epochs,tr,va,history[-1]['pred_std']))
    if best_state is None:
        raise RuntimeError('No finite validation checkpoint')
    path = CHECKPOINTS[mode]
    temp = path.with_suffix('.tmp')
    torch.save(dict(state_dict=best_state, mode=mode, size=W, best_val_mse=best,
                    calibration=projector.signature() if projector else None,
                    train_episodes=train_ids, val_episodes=val_ids, seed=SEED, history=history), str(temp))
    os.replace(str(temp), str(path))
    print('Saved:', path, '| Best validation MSE:', round(best,5))
    return history