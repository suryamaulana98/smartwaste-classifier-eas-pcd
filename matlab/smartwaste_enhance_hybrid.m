function [Ihyb, info] = smartwaste_enhance_hybrid(Iorig, params)
% =========================================================================
% TAHAP 1: IMAGE ENHANCEMENT & RESTORATION HYBRID (MODUL 1 & MODUL 2)
% Proyek Akhir EAS : SmartWaste Classifier
% Kelompok         : Surya Maulana Akhmad (240411100160)
%                    Reno Syaelendra      (240411100020)
% Kelas            : Pengolahan Citra B - Teknik Informatika UTM
% =========================================================================
% Pipeline Hybrid Terintegrasi (Modul 1 Hybrid B + Modul 2 Hybrid B):
%   1) Median Filter 3x3 per kanal RGB (reduksi impulse noise, jaga tepi)
%   2) Konversi RGB -> CIELAB (L*a*b*) agar rona warna material terjaga
%   3) Adaptive Local Wiener Filter [3x3] pada kanal L* (restorasi Modul 2)
%   4) CLAHE (adapthisteq) pada kanal L* (enhancement kontras lokal Modul 1)
%   5) Unsharp Masking (imsharpen) untuk penajaman tepi & tekstur mikro
% =========================================================================

if nargin < 2 || isempty(params)
    params = struct();
end
if ~isfield(params, 'medWin'),      params.medWin      = [3 3];   end
if ~isfield(params, 'wienerWin'),   params.wienerWin   = [3 3];   end
if ~isfield(params, 'clipLimit'),   params.clipLimit   = 0.015;   end
if ~isfield(params, 'numTiles'),    params.numTiles    = [8 8];   end
if ~isfield(params, 'sharpRadius'), params.sharpRadius = 1.2;     end
if ~isfield(params, 'sharpAmount'), params.sharpAmount = 0.75;    end
if ~isfield(params, 'sharpThresh'), params.sharpThresh = 0.02;    end

% Pastikan citra RGB uint8
if size(Iorig, 3) == 1
    Iorig = cat(3, Iorig, Iorig, Iorig);
end
if ~isa(Iorig, 'uint8')
    Iorig = im2uint8(Iorig);
end

% Langkah 1: Reduksi derau impuls per kanal dengan Median Filter 3x3
Imed = Iorig;
for ch = 1:3
    Imed(:,:,ch) = medfilt2(Iorig(:,:,ch), params.medWin, 'symmetric');
end

% Langkah 2-3: Restorasi Wiener & CLAHE pada kanal luminansi L* (CIELAB)
Ilab = rgb2lab(Imed);
L = Ilab(:,:,1) / 100;
L_wiener = wiener2(L, params.wienerWin);
L_clahe  = adapthisteq(min(max(L_wiener, 0), 1), ...
    'ClipLimit', params.clipLimit, 'NumTiles', params.numTiles);

Ilab_w = Ilab;
Ilab_w(:,:,1) = min(max(L_wiener, 0), 1) * 100;
Iwiener = im2uint8(lab2rgb(Ilab_w, 'OutputType', 'double'));

Ilab(:,:,1) = L_clahe * 100;
Iclahe = im2uint8(lab2rgb(Ilab, 'OutputType', 'double'));

% Langkah 4: Penajaman tepi & detail tekstur mikro dengan Unsharp Masking
Ihyb = imsharpen(Iclahe, ...
    'Radius', params.sharpRadius, ...
    'Amount', params.sharpAmount, ...
    'Threshold', params.sharpThresh);

% Hitung metrik kuantitatif perbandingan sebelum vs sesudah enhancement
if nargout > 1
    g0 = rgb2gray(Iorig);
    g1 = rgb2gray(Ihyb);
    hSobel = fspecial('sobel');
    d0 = double(g0); d1 = double(g1);
    gx0 = imfilter(d0, hSobel, 'replicate'); gy0 = imfilter(d0, hSobel', 'replicate');
    gx1 = imfilter(d1, hSobel, 'replicate'); gy1 = imfilter(d1, hSobel', 'replicate');

    info = struct();
    info.params   = params;
    info.Imed     = Imed;
    info.Iwiener  = Iwiener;
    info.Iclahe   = Iclahe;
    info.entOrig  = entropy(g0);
    info.entHyb   = entropy(g1);
    info.stdOrig  = std(d0(:));
    info.stdHyb   = std(d1(:));
    info.gradOrig = mean(sqrt(gx0(:).^2 + gy0(:).^2));
    info.gradHyb  = mean(sqrt(gx1(:).^2 + gy1(:).^2));
    info.meanOrig = mean(d0(:));
    info.meanHyb  = mean(d1(:));
end
end
