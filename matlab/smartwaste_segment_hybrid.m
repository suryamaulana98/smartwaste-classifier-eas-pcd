function [BW_clean, I_roi, info] = smartwaste_segment_hybrid(Iin, mode)
% =========================================================================
% TAHAP 2: IMAGE SEGMENTATION HYBRID + MORFOLOGI HYBRID (MODUL 3 & MODUL 4)
% Proyek Akhir EAS : SmartWaste Classifier
% Kelompok         : Surya Maulana Akhmad (240411100160)
%                    Reno Syaelendra      (240411100020)
% Kelas            : Pengolahan Citra B - Teknik Informatika UTM
% =========================================================================
% Menerima citra keluaran Tahap 1 (Ihyb) dan memisahkan objek sampah dari
% latar belakang menggunakan:
%   - Modul 3 (Hybrid P2 Optimal): Gaussian Smooth (sigma=1.0) +
%     CIE L*a*b* Color (0.65*L*, wc=1.4) + Multi-Scale Gabor Texture
%     rotasi-invarian (wt=0.4) + Spatial Prior (ws=0.25) -> K-Means (k=2)
%     + Border-Prior Foreground Selection.
%   - Modul 4 (Hybrid M4 Optimal): imopen(disk,4) -> imclose(disk,7) ->
%     imfill('holes') -> bwareafilt(1) -> imopen(disk,2) -> imfill('holes').
%   - Mode 'otsu' disediakan untuk pembandingan baseline Otsu Global.
% =========================================================================

if nargin < 2 || isempty(mode)
    mode = 'hybrid';
end

if size(Iin, 3) == 1
    Iin = cat(3, Iin, Iin, Iin);
end
if ~isa(Iin, 'uint8')
    Iin = im2uint8(Iin);
end

[M, N, ~] = size(Iin);
Igray_full = rgb2gray(Iin);

% Downscale resolusi kerja (maks 160 px) agar Gabor + K-Means cepat & stabil
maxWorkDim = 160;
scale = min(1, maxWorkDim / max(M, N));
if scale < 1
    Iw = imresize(Iin, scale);
else
    Iw = Iin;
end
[mw, nw, ~] = size(Iw);
Nw = mw * nw;
Igw = rgb2gray(Iw);

% Bingkai tepi (border-prior latar belakang)
bwB = max(4, min(12, floor(min(mw, nw) / 14)));
borderMaskW = false(mw, nw);
borderMaskW(1:bwB, :) = true;
borderMaskW(end-bwB+1:end, :) = true;
borderMaskW(:, 1:bwB) = true;
borderMaskW(:, end-bwB+1:end) = true;

% Baseline Otsu Global (selalu dihitung untuk pembandingan kuantitatif)
T_otsu = graythresh(Igw);
BW_otsu_w = imbinarize(Igw, T_otsu);
if mean(BW_otsu_w(borderMaskW)) > 0.5
    BW_otsu_w = ~BW_otsu_w;
end

if strcmpi(mode, 'otsu')
    BW_raw_w = BW_otsu_w;
else
    % --- MODUL 3: Hybrid P2 (Gaussian + CIE Lab + Multi-Scale Gabor + Spatial) ---
    Iw_s = imgaussfilt(Iw, 1.0);
    Ilab_w = rgb2lab(Iw_s);

    % Multi-Scale Gabor Bank (4 skala x 4 orientasi -> ringkas rotasi-invarian)
    wavelength = [4, 8, 16, 32];
    orientation = [0, 45, 90, 135];
    gBank = gabor(wavelength, orientation);
    gabormag = imgaborfilt(Igw, gBank);
    for gi = 1:length(gBank)
        sigmaG = 0.5 * gBank(gi).Wavelength;
        gabormag(:,:,gi) = imgaussfilt(gabormag(:,:,gi), 2.0 * sigmaG);
    end

    nW = numel(wavelength);
    gaborScale = zeros(mw, nw, nW);
    for wi = 1:nW
        idxW = find(abs([gBank.Wavelength] - wavelength(wi)) < 1e-6);
        gaborScale(:,:,wi) = mean(gabormag(:,:,idxW), 3);
    end

    % Normalisasi Z-score per kelompok fitur (identik Modul 3)
    Fc = zscore_local(reshape(double(Ilab_w), Nw, 3));
    Fc(:,1) = 0.65 * Fc(:,1);  % Kurangi sensitivitas bayangan pada L*

    Ft = zscore_local(reshape(gaborScale, Nw, nW)) / sqrt(nW / 3);

    [Xg, Yg] = meshgrid(1:nw, 1:mw);
    Fs = zscore_local([Xg(:), Yg(:)]) / sqrt(2 / 3);

    % Pembobotan Hybrid P2 Optimal Modul 3: wc=1.4, wt=0.4, ws=0.25
    F_hyb = [1.4 * Fc, 0.4 * Ft, 0.25 * Fs];
    rng(160, 'twister');
    idxK = kmeans_fast_2(F_hyb);
    L_map = reshape(idxK, mw, nw);

    % Border-Prior Foreground Selection: klaster paling sedikit di border = objek
    bFrac1 = mean(L_map(borderMaskW) == 1);
    bFrac2 = mean(L_map(borderMaskW) == 2);
    if bFrac1 <= bFrac2
        BW_raw_w = (L_map == 1);
    else
        BW_raw_w = (L_map == 2);
    end

    % Fallback keamanan bila mask terlalu kecil (<1.5%) atau memenuhi >92% citra
    areaFrac = mean(BW_raw_w(:));
    if areaFrac < 0.015 || areaFrac > 0.92
        BW_raw_w = BW_otsu_w;
    end
end

% Kembalikan mask ke resolusi penuh citra
if scale < 1
    BW_raw  = imresize(BW_raw_w,  [M, N], 'nearest');
    BW_otsu = imresize(BW_otsu_w, [M, N], 'nearest');
else
    BW_raw  = BW_raw_w;
    BW_otsu = BW_otsu_w;
end

% --- MODUL 4: Penyempurnaan Morfologi Hybrid M4 Optimal ---
% Open(disk,4) -> Close(disk,7) -> imfill('holes') -> Largest CC -> Open(disk,2)
rScale = max(0.5, min(1.0, min(M, N) / 300));
rOpen1 = max(2, round(4 * rScale));
rClose = max(3, round(7 * rScale));
rOpen2 = max(1, round(2 * rScale));

BW_m = imopen(BW_raw, strel('disk', rOpen1));
BW_m = imclose(BW_m, strel('disk', rClose));
BW_m = imfill(BW_m, 'holes');
BW_m = bwareaopen(BW_m, max(50, round(0.002 * M * N)));
if any(BW_m(:))
    BW_clean = bwareafilt(BW_m, 1);
    BW_clean = imfill(imopen(BW_clean, strel('disk', rOpen2)), 'holes');
else
    BW_clean = BW_raw;
end

% Fallback terakhir jika morfologi menghapus seluruh piksel
if ~any(BW_clean(:))
    BW_clean = BW_otsu;
    if ~any(BW_clean(:))
        BW_clean = true(M, N);
    end
end

% Buat citra ROI tersegmentasi (latar belakang dimasking menjadi hitam)
I_roi = bsxfun(@times, Iin, cast(BW_clean, class(Iin)));

if nargout > 2
    % BoundingBox crop ROI objek untuk ekstraksi GLCM & visualisasi
    stMain = regionprops('table', BW_clean, 'Area', 'BoundingBox', 'Centroid', ...
        'Circularity', 'Eccentricity', 'Extent', 'MajorAxisLength', ...
        'MinorAxisLength', 'Orientation', 'Perimeter', 'Solidity');
    if height(stMain) > 0
        [~, iMax] = max(stMain.Area);
        bb = round(stMain.BoundingBox(iMax, :));
        r1 = max(1, bb(2)); r2 = min(M, bb(2) + bb(4) - 1);
        c1 = max(1, bb(1)); c2 = min(N, bb(1) + bb(3) - 1);
    else
        r1 = 1; r2 = M; c1 = 1; c2 = N;
        bb = [1, 1, N, M];
    end
    I_crop_rgb  = Iin(r1:r2, c1:c2, :);
    I_crop_gray = Igray_full(r1:r2, c1:c2);

    % Metrik evaluasi segmentasi objektif (identik Modul 3)
    Ilab_full = rgb2lab(Iin);
    LabMat = reshape(double(Ilab_full), M * N, 3);
    fgIdx = BW_clean(:);
    bgIdx = ~fgIdx;
    if any(fgIdx) && any(bgIdx)
        deltaE = norm(mean(LabMat(fgIdx, :), 1) - mean(LabMat(bgIdx, :), 1));
    else
        deltaE = 0;
    end

    % Edge Alignment terhadap tepi Canny (Modul 3)
    E_canny = edge(Igray_full, 'Canny');
    E_dil   = imdilate(E_canny, strel('disk', 3));
    P_mask  = bwperim(BW_clean);
    if any(P_mask(:))
        edgeAlignPct = 100 * sum(P_mask(:) & E_dil(:)) / sum(P_mask(:));
    else
        edgeAlignPct = 0;
    end

    % Boundary, Skeleton, & Endpoints (Modul 4)
    B_list = bwboundaries(BW_clean, 8);
    try
        BW_skel = bwskel(BW_clean, 'MinBranchLength', 15);
    catch
        BW_skel = bwmorph(BW_clean, 'skel', Inf);
    end
    BW_endp = bwmorph(BW_skel, 'endpoints');

    % Overlay visualisasi (batas hijau + skeleton kuning)
    I_overlay = Iin;
    perimDil = imdilate(P_mask, strel('disk', 1));
    skelDil  = imdilate(BW_skel, strel('disk', 1));
    Rch = I_overlay(:,:,1); Gch = I_overlay(:,:,2); Bch = I_overlay(:,:,3);
    Rch(perimDil) = 0;   Gch(perimDil) = 230; Bch(perimDil) = 70;
    Rch(skelDil)  = 255; Gch(skelDil)  = 210; Bch(skelDil)  = 0;
    I_overlay = cat(3, Rch, Gch, Bch);

    info = struct();
    info.mode          = mode;
    info.BW_raw        = BW_raw;
    info.BW_otsu       = BW_otsu;
    info.I_crop_rgb    = I_crop_rgb;
    info.I_crop_gray   = I_crop_gray;
    info.I_overlay     = I_overlay;
    info.bbox          = [r1, r2, c1, c2];
    info.areaPct       = 100 * mean(BW_clean(:));
    info.areaPctOtsu   = 100 * mean(BW_otsu(:));
    info.deltaE        = deltaE;
    info.edgeAlignPct  = edgeAlignPct;
    info.numCompRaw    = bwconncomp(BW_raw).NumObjects;
    info.numCompOtsu   = bwconncomp(BW_otsu).NumObjects;
    info.numCompClean  = bwconncomp(BW_clean).NumObjects;
    info.boundaries    = B_list;
    info.skeleton      = BW_skel;
    info.endpoints     = BW_endp;
    info.skelPx        = sum(BW_skel(:));
    info.endPts        = sum(BW_endp(:));
    info.regionTable   = stMain;
end
end

function Z = zscore_local(X)
mu = mean(X, 1);
sd = std(X, 0, 1);
sd(sd < 1e-9) = 1;
Z = bsxfun(@rdivide, bsxfun(@minus, X, mu), sd);
end

function idx = kmeans_fast_2(X)
% K-Means cepat & deterministik k=2 (kompatibel tanpa/dengan Statistics Toolbox)
try
    idx = kmeans(X, 2, 'MaxIter', 80, 'Replicates', 2);
catch
    % Fallback Lloyd K-Means deterministik
    n = size(X, 1);
    [~, i1] = min(sum(X.^2, 2));
    [~, i2] = max(sum(X.^2, 2));
    C = [X(i1, :); X(i2, :)];
    idx = ones(n, 1);
    for it = 1:40
        d1 = sum(bsxfun(@minus, X, C(1,:)).^2, 2);
        d2 = sum(bsxfun(@minus, X, C(2,:)).^2, 2);
        idxNew = ones(n, 1);
        idxNew(d2 < d1) = 2;
        if isequal(idxNew, idx), break; end
        idx = idxNew;
        if any(idx == 1), C(1,:) = mean(X(idx == 1, :), 1); end
        if any(idx == 2), C(2,:) = mean(X(idx == 2, :), 1); end
    end
end
end
