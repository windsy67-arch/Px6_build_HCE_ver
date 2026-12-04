// PX 6 - chess engine for ChessPX. Freestanding C++17 (no libc, no exceptions, no RTTI), builds to a tiny WASM module.
// ABI (identical to PX 2..5): px_init(), px_io() -> int32[8192], px_search(), px_perft(depth). Imports: env.px_now() -> f64 ms.
//
//   io in : [0..63] board (a8=0 .. h1=63; 1..6 = P N B R Q K, +8 = black), [64] side (0 white), [65] castling (1=K 2=Q 4=k 8=q), [66] ep square or -1,
//           [67] halfmove, [68] fullmove, [69] mode (0 random, 1 skill-limited, 2 full strength), [70] ms, [71] max depth, [72] qsearch depth,
//           [73] T*1000, [74] slip*1000, [75] missed-mate*1000, [76] style, [77] seed, [78] #earlier positions, [100 + 67*i ..] those positions
//   io out: [0]=from, [1]=to, [2]=promotion (2..5 = N B R Q), [3]=score (cp, mate = 30000-ply), [4]=depth, [5]=nodes, [6]=1 if a move was found
#include <stdint.h>
#include <stddef.h>
typedef uint64_t U64; typedef int64_t S64; typedef uint32_t U32; typedef int32_t S32; typedef uint16_t U16; typedef int16_t S16; typedef int8_t S8; typedef uint8_t U8;

#ifdef PX_NATIVE
#include <time.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
static double px_now(){ timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec*1000.0 + ts.tv_nsec/1e6; }
#else
extern "C" __attribute__((import_module("env"), import_name("px_now"))) double px_now();
extern "C" {
__attribute__((optnone, noinline)) void* memset(void* d, int c, size_t n){ U8* p = (U8*)d; while(n--) *p++ = (U8)c; return d; }
__attribute__((optnone, noinline)) void* memcpy(void* d, const void* s, size_t n){ U8* p = (U8*)d; const U8* q = (const U8*)s; while(n--) *p++ = *q++; return d; }
__attribute__((optnone, noinline)) void* memmove(void* d, const void* s, size_t n){ U8* p = (U8*)d; const U8* q = (const U8*)s; if(p < q){ while(n--) *p++ = *q++; } else { p += n; q += n; while(n--) *--p = *--q; } return d; }
}
#endif

#define INLINE static inline __attribute__((always_inline))
static const int INF = 32000, MATE = 30000, MATE_IN_MAX = MATE - 200, MAXPLY = 128, NONE = -32001;
enum { WHITE = 0, BLACK = 1 };
enum { PAWN = 1, KNIGHT = 2, BISHOP = 3, ROOK = 4, QUEEN = 5, KING = 6 };

INLINE int popcnt(U64 b){ return __builtin_popcountll(b); }
INLINE int lsb(U64 b){ return __builtin_ctzll(b); }
INLINE int poplsb(U64& b){ int s = __builtin_ctzll(b); b &= b - 1; return s; }
INLINE U64 bit(int s){ return 1ULL << s; }
INLINE int rankOf(int s){ return s >> 3; }
INLINE int fileOf(int s){ return s & 7; }
static void zero(void* p, size_t n){ U8* q = (U8*)p; for(size_t i = 0; i < n; i++) q[i] = 0; }

/* ---------- small math helpers (no libm) ---------- */
static double plog(double x){ if(x <= 0) return -50; int e = 0; while(x >= 2){ x *= 0.5; e++; } while(x < 1){ x *= 2; e--; }
  double t = (x - 1) / (x + 1), t2 = t*t, s = 0, p = t; for(int i = 1; i < 30; i += 2){ s += p / i; p *= t2; } return 2*s + e*0.6931471805599453; }
static double pexp(double x){ if(x < -60) return 0; if(x > 60) x = 60; double y = x*1.4426950408889634; int k = (int)y; if((double)k > y) k--; double z = (y - k)*0.6931471805599453, s = 1, t = 1;
  for(int i = 1; i < 14; i++){ t *= z / i; s += t; } while(k > 0){ s *= 2; k--; } while(k < 0){ s *= 0.5; k++; } return s; }

/* ---------- random ---------- */
static U64 rngState = 0x9E3779B97F4A7C15ULL;
static U64 rnd64(){ rngState ^= rngState >> 12; rngState ^= rngState << 25; rngState ^= rngState >> 27; return rngState * 2685821657736338717ULL; }
static double rnd01(){ return (double)(rnd64() >> 11) / 9007199254740992.0; }

/* ---------- attack tables ---------- */
static U64 PawnAtt[2][64], KnightAtt[64], KingAtt[64], Between[64][64], LineBB[64][64];
static U64 FileBB[8], RankBB[8], AdjFiles[8], PassedMask[2][64], AdjAhead[2][64], FileBehind[2][64], AdjSameRank[64], KZ[2][64];
static U8 Dist[64][64];
struct Magic { U64 mask, magic; U64* att; int shift; };
static Magic rookM[64], bishM[64];
static U64 rookTable[102400], bishTable[5248];
static bool tablesReady = false;

static U64 slowAtt(int sq, U64 occ, const int* dr, const int* df){
  U64 r = 0; for(int d = 0; d < 4; d++){ int rr = rankOf(sq) + dr[d], ff = fileOf(sq) + df[d]; while(rr >= 0 && rr < 8 && ff >= 0 && ff < 8){ int s = rr*8 + ff; r |= bit(s); if(occ & bit(s)) break; rr += dr[d]; ff += df[d]; } } return r; }
static const int RDR[4] = {1,-1,0,0}, RDF[4] = {0,0,1,-1}, BDR[4] = {1,1,-1,-1}, BDF[4] = {1,-1,1,-1};
INLINE U64 rookAtt(int sq, U64 occ){ const Magic& m = rookM[sq]; return m.att[((occ & m.mask) * m.magic) >> m.shift]; }
INLINE U64 bishAtt(int sq, U64 occ){ const Magic& m = bishM[sq]; return m.att[((occ & m.mask) * m.magic) >> m.shift]; }
INLINE U64 queenAtt(int sq, U64 occ){ return rookAtt(sq, occ) | bishAtt(sq, occ); }

static void initMagics(bool rook, Magic* M, U64* table){
  const int* dr = rook ? RDR : BDR; const int* df = rook ? RDF : BDF; int off = 0;
  static U64 occs[4096], refs[4096]; static int epoch[4096]; int cnt = 0; zero(epoch, sizeof(epoch));
  for(int sq = 0; sq < 64; sq++){
    U64 edges = ((RankBB[0] | RankBB[7]) & ~RankBB[rankOf(sq)]) | ((FileBB[0] | FileBB[7]) & ~FileBB[fileOf(sq)]);
    U64 mask = slowAtt(sq, 0, dr, df) & ~edges; int n = popcnt(mask);
    M[sq].mask = mask; M[sq].shift = 64 - n; M[sq].att = table + off;
    U64 b = 0; int size = 0; do { occs[size] = b; refs[size] = slowAtt(sq, b, dr, df); size++; b = (b - mask) & mask; } while(b);
    for(;;){
      U64 mg = rnd64() & rnd64() & rnd64(); if(popcnt((mask * mg) >> 56) < 6) continue;
      cnt++; bool ok = true;
      for(int i = 0; i < size && ok; i++){ int idx = (int)((occs[i] * mg) >> M[sq].shift);
        if(epoch[idx] != cnt){ epoch[idx] = cnt; M[sq].att[idx] = refs[i]; } else if(M[sq].att[idx] != refs[i]) ok = false; }
      if(ok){ M[sq].magic = mg; break; }
    }
    off += size;
  }
}
static void initTables(){
  if(tablesReady) return; tablesReady = true; int s, t;
  for(s = 0; s < 8; s++){ FileBB[s] = 0; RankBB[s] = 0; }
  for(s = 0; s < 64; s++){ FileBB[fileOf(s)] |= bit(s); RankBB[rankOf(s)] |= bit(s); }
  for(s = 0; s < 8; s++) AdjFiles[s] = (s > 0 ? FileBB[s-1] : 0) | (s < 7 ? FileBB[s+1] : 0);
  for(s = 0; s < 64; s++){
    int r = rankOf(s), f = fileOf(s); U64 kn = 0, kg = 0, pw = 0, pb = 0;
    static const int ndr[8] = {1,2,2,1,-1,-2,-2,-1}, ndf[8] = {2,1,-1,-2,-2,-1,1,2};
    for(int i = 0; i < 8; i++){ int rr = r + ndr[i], ff = f + ndf[i]; if(rr >= 0 && rr < 8 && ff >= 0 && ff < 8) kn |= bit(rr*8 + ff); }
    for(int dr = -1; dr <= 1; dr++) for(int df = -1; df <= 1; df++){ if(!dr && !df) continue; int rr = r + dr, ff = f + df; if(rr >= 0 && rr < 8 && ff >= 0 && ff < 8) kg |= bit(rr*8 + ff); }
    if(r < 7){ if(f > 0) pw |= bit(s + 7); if(f < 7) pw |= bit(s + 9); }
    if(r > 0){ if(f > 0) pb |= bit(s - 9); if(f < 7) pb |= bit(s - 7); }
    KnightAtt[s] = kn; KingAtt[s] = kg; PawnAtt[WHITE][s] = pw; PawnAtt[BLACK][s] = pb;
    U64 sameRankAdj = 0; if(f > 0) sameRankAdj |= bit(s - 1); if(f < 7) sameRankAdj |= bit(s + 1); AdjSameRank[s] = sameRankAdj;
    for(int c = 0; c < 2; c++){
      U64 ahead = 0, behind = 0; for(int rr = 0; rr < 8; rr++){ if((c == WHITE && rr > r) || (c == BLACK && rr < r)) ahead |= RankBB[rr]; if((c == WHITE && rr < r) || (c == BLACK && rr > r)) behind |= RankBB[rr]; }
      AdjAhead[c][s] = AdjFiles[f] & ahead; PassedMask[c][s] = (AdjFiles[f] | FileBB[f]) & ahead; FileBehind[c][s] = FileBB[f] & behind;
      // king zone for the king of colour c on s: 3x3 plus the three squares two ranks in front of it
      U64 z = kg | bit(s); int fr = r + (c == WHITE ? 2 : -2); if(fr >= 0 && fr < 8){ for(int df = -1; df <= 1; df++){ int ff = f + df; if(ff >= 0 && ff < 8) z |= bit(fr*8 + ff); } }
      KZ[c][s] = z;
    }
  }
  for(s = 0; s < 64; s++) for(t = 0; t < 64; t++){ int dr = rankOf(s) - rankOf(t), df = fileOf(s) - fileOf(t); if(dr < 0) dr = -dr; if(df < 0) df = -df; Dist[s][t] = dr > df ? dr : df; }
  initMagics(true, rookM, rookTable); initMagics(false, bishM, bishTable);
  for(s = 0; s < 64; s++) for(t = 0; t < 64; t++){
    Between[s][t] = 0; LineBB[s][t] = 0; if(s == t) continue;
    if(rookAtt(s, 0) & bit(t)){ LineBB[s][t] = (rookAtt(s, 0) & rookAtt(t, 0)) | bit(s) | bit(t); Between[s][t] = rookAtt(s, bit(t)) & rookAtt(t, bit(s)); }
    else if(bishAtt(s, 0) & bit(t)){ LineBB[s][t] = (bishAtt(s, 0) & bishAtt(t, 0)) | bit(s) | bit(t); Between[s][t] = bishAtt(s, bit(t)) & bishAtt(t, bit(s)); }
  }
}

/* ---------- zobrist ---------- */
static U64 ZP[16][64], ZC[16], ZE[8], ZS;
static void initZobrist(){ U64 save = rngState; rngState = 0x1234567890ABCDEFULL; for(int p = 0; p < 16; p++) for(int s = 0; s < 64; s++) ZP[p][s] = rnd64(); for(int i = 0; i < 16; i++) ZC[i] = rnd64(); for(int i = 0; i < 8; i++) ZE[i] = rnd64(); ZS = rnd64(); rngState = save; }

/* ---------- tunable evaluation parameters ---------- */
enum { P_BP_MG, P_BP_EG, P_ISO_MG, P_ISO_EG, P_DBL_MG, P_DBL_EG, P_SUP, P_PHA, P_PPB2, P_PPB3, P_PPB4, P_PPB5, P_PPB6, P_PPE2, P_PPE3, P_PPE4, P_PPE5, P_PPE6,
  P_PFREE, P_PSAFE, P_PBLK_MG, P_PBLK_EG, P_KD_OPP, P_KD_OWN, P_MOBW_N, P_MOBW_B, P_MOBW_R, P_MOBW_Q, P_MOBE_N, P_MOBE_B, P_MOBE_R, P_MOBE_Q, P_MOBB_N, P_MOBB_B, P_MOBB_R, P_MOBB_Q,
  P_ROPEN_MG, P_ROPEN_EG, P_RSEMI_MG, P_RSEMI_EG, P_R7_MG, P_R7_EG, P_OUT_MG, P_OUT_EG, P_PATT_MG, P_PATT_EG, P_TEMPO, P_KS_DIV, P_KAW_N, P_KAW_B, P_KAW_R, P_KAW_Q,
  P_SH1, P_SH2, P_SH3, P_SHMISS, P_SHOPEN, P_KS_CAP, P_KS_EG, P_NSCAL };
static const int SCAL_DEF[P_NSCAL] = { 28,46,10,14,8,16,2,3, 6,12,24,46,80, 12,24,46,84,140, 3,2,1,3,5,2, 4,5,2,1, 4,5,4,2, 4,6,7,13, 22,10,10,6,10,22,18,8,22,14,10,16, 2,2,3,5, 12,7,3,14,12,380,4 };
static int PS[P_NSCAL];              // scalar parameters
static int MATMG[7], MATEG[7];       // material (index = piece type)
static int PSTMG[7][32], PSTEG[7][32];   // piece-square tables, file-symmetric: [type][rank*4 + min(file, 7-file)], rank from the owner's side
static S16 MGT[16][64], EGT[16][64]; // expanded, signed (white +, black -), indexed [piece code][square]
static int KSTAB[200];
static const int SV[7] = {0, 100, 320, 330, 500, 900, 20000};   // exchange values
static const int PHW[7] = {0, 0, 1, 1, 2, 4, 0};
static const int CFV[8] = {-3,-1,1,3,3,1,-1,-3};
static void defaultParams(){
  for(int i = 0; i < P_NSCAL; i++) PS[i] = SCAL_DEF[i];
  static const int MG0[7] = {0,88,330,345,500,990,0}, EG0[7] = {0,102,300,315,540,1010,0}; for(int t = 0; t < 7; t++){ MATMG[t] = MG0[t]; MATEG[t] = EG0[t]; }
  static const int KB[8] = {10,26,14,-6,-12,0,30,14}; static const int PMG[8] = {0,0,3,9,17,31,52,0}, PEG[8] = {0,0,4,10,22,46,84,0}, PF[4] = {-4,-2,2,8}, RF[4] = {-2,0,2,5};
  for(int t = 1; t <= 6; t++) for(int rr = 0; rr < 8; rr++) for(int f = 0; f < 4; f++){
    int cent = CFV[f] + CFV[rr], mg = 0, eg = 0;
    if(t == 1){ mg = PMG[rr]; if(rr >= 2 && rr <= 4) mg += PF[f]; eg = PEG[rr] + (f == 0 ? -3 : 0); }
    else if(t == 2){ mg = 5*cent - (rr == 0 ? 10 : 0); eg = 4*cent; }
    else if(t == 3){ mg = 3*cent - (rr == 0 ? 8 : 0) + ((f == rr || f == 7 - rr) ? 3 : 0); eg = 2*cent; }
    else if(t == 4){ mg = RF[f]; eg = rr; }
    else if(t == 5){ mg = cent; eg = 3*cent; }
    else { mg = rr == 0 ? KB[f] : rr == 1 ? -12 : rr == 2 ? -30 : -50; eg = 9*cent; }
    PSTMG[t][rr*4 + f] = mg; PSTEG[t][rr*4 + f] = eg;
  }
}
static void rebuildTables();
static void pawnCacheClear();
static void rebuildParams(){
  for(int t = 1; t <= 6; t++) for(int c = 0; c < 2; c++) for(int s = 0; s < 64; s++){
    int rr = c == WHITE ? rankOf(s) : 7 - rankOf(s), f = fileOf(s), ff = f < 4 ? f : 7 - f, k = rr*4 + ff, sg = c == WHITE ? 1 : -1;
    MGT[t | (c << 3)][s] = (S16)(sg*(PSTMG[t][k] + MATMG[t])); EGT[t | (c << 3)][s] = (S16)(sg*(PSTEG[t][k] + MATEG[t]));
  }
  for(int i = 0; i < 200; i++){ int v = i*i / PS[P_KS_DIV]; KSTAB[i] = v < PS[P_KS_CAP] ? v : PS[P_KS_CAP]; }
  pawnCacheClear();
}

/* ---------- position ---------- */
static U64 pcs[7], col[2], occAll; static S8 board[64];
static int side, castleR, epSq, halfm, fullm, gmg, geg, gphase;
static U64 gkey, gpkey;
struct St { U64 key, pkey; int castle, ep, half, cap, mg, eg, ph; };
static St stk[2100]; static int sp;
static U64 keyHist[2100];

INLINE int kingSq(int c){ return lsb(pcs[KING] & col[c]); }
INLINE U64 attackersTo(int sq, U64 occ){
  return (PawnAtt[BLACK][sq] & pcs[PAWN] & col[WHITE]) | (PawnAtt[WHITE][sq] & pcs[PAWN] & col[BLACK]) | (KnightAtt[sq] & pcs[KNIGHT]) | (KingAtt[sq] & pcs[KING])
       | (bishAtt(sq, occ) & (pcs[BISHOP] | pcs[QUEEN])) | (rookAtt(sq, occ) & (pcs[ROOK] | pcs[QUEEN]));
}
INLINE bool attackedBy(int sq, int by){ return (attackersTo(sq, occAll) & col[by]) != 0; }

INLINE void putPiece(int code, int s){
  int t = code & 7, c = code >> 3; board[s] = (S8)code; pcs[t] |= bit(s); col[c] |= bit(s); occAll |= bit(s);
  gkey ^= ZP[code][s]; gmg += MGT[code][s]; geg += EGT[code][s]; gphase += PHW[t]; if(t == PAWN) gpkey ^= ZP[code][s];
}
INLINE void delPiece(int s){
  int code = board[s], t = code & 7, c = code >> 3; board[s] = 0; pcs[t] &= ~bit(s); col[c] &= ~bit(s); occAll &= ~bit(s);
  gkey ^= ZP[code][s]; gmg -= MGT[code][s]; geg -= EGT[code][s]; gphase -= PHW[t]; if(t == PAWN) gpkey ^= ZP[code][s];
}
static U64 computeKey(){ U64 k = 0; for(int s = 0; s < 64; s++) if(board[s]) k ^= ZP[(int)board[s]][s]; k ^= ZC[castleR]; if(epSq >= 0) k ^= ZE[epSq & 7]; if(side) k ^= ZS; return k; }
static void clearPos(){ zero(pcs, sizeof(pcs)); col[0] = col[1] = occAll = 0; zero(board, sizeof(board)); side = 0; castleR = 0; epSq = -1; halfm = 0; fullm = 1; gmg = geg = gphase = 0; gkey = gpkey = 0; sp = 0; }
// load from the ABI layout at a[o..o+66]; board index i (a8 = 0) maps to internal square i ^ 56
static void setupIO(const S32* a, int o){
  clearPos();
  for(int i = 0; i < 64; i++){ int p = a[o + i]; if(p) putPiece(p, i ^ 56); }
  side = a[o + 64] ? 1 : 0; castleR = a[o + 65] & 15; epSq = -1; int e = a[o + 66];
  if(e >= 0 && e < 64){ int es = e ^ 56; U64 can = PawnAtt[side ^ 1][es] & pcs[PAWN] & col[side]; if(can) epSq = es; }
  gkey ^= ZC[castleR]; if(epSq >= 0) gkey ^= ZE[epSq & 7]; if(side) gkey ^= ZS;
}

/* ---------- moves ---------- */
typedef U16 Move;
enum { MT_NORMAL = 0, MT_PROMO = 1, MT_EP = 2, MT_CASTLE = 3 };
INLINE int mFrom(Move m){ return m & 63; } INLINE int mTo(Move m){ return (m >> 6) & 63; } INLINE int mType(Move m){ return m >> 14; } INLINE int mPromo(Move m){ return ((m >> 12) & 3) + 2; }
INLINE Move mk(int f, int t, int ty = 0, int pr = 0){ return (Move)(f | (t << 6) | (pr << 12) | (ty << 14)); }
static U8 CMASK[64];
static void initCastleMask(){ for(int i = 0; i < 64; i++) CMASK[i] = 15; CMASK[4] = 12; CMASK[0] = 13; CMASK[7] = 14; CMASK[60] = 3; CMASK[56] = 7; CMASK[63] = 11; }

static void doMove(Move m){
  int f = mFrom(m), t = mTo(m), ty = mType(m), us = side, them = us ^ 1, pc = board[f], cap = board[t];
  St& s = stk[sp++]; s.key = gkey; s.pkey = gpkey; s.castle = castleR; s.ep = epSq; s.half = halfm; s.mg = gmg; s.eg = geg; s.ph = gphase;
  gkey ^= ZC[castleR]; if(epSq >= 0) gkey ^= ZE[epSq & 7];
  halfm++; epSq = -1;
  if(ty == MT_EP){ cap = board[t + (us == WHITE ? -8 : 8)]; delPiece(t + (us == WHITE ? -8 : 8)); halfm = 0; }
  else if(cap){ delPiece(t); halfm = 0; }
  s.cap = cap;
  delPiece(f);
  if(ty == MT_PROMO) putPiece((mPromo(m)) | (us << 3), t); else putPiece(pc, t);
  if((pc & 7) == PAWN){ halfm = 0; if(((f ^ t) == 16)){ int e = (f + t) >> 1; if(PawnAtt[us][e] & pcs[PAWN] & col[them]) epSq = e; } }
  if(ty == MT_CASTLE){ int rf, rt; if(t > f){ rf = t + 1; rt = t - 1; } else { rf = t - 2; rt = t + 1; } int rc = board[rf]; delPiece(rf); putPiece(rc, rt); }
  castleR &= CMASK[f] & CMASK[t];
  gkey ^= ZC[castleR]; if(epSq >= 0) gkey ^= ZE[epSq & 7]; gkey ^= ZS; side = them;
  keyHist[sp] = gkey;
}
static void undoMove(Move m){
  int f = mFrom(m), t = mTo(m), ty = mType(m); side ^= 1; int us = side; St& s = stk[--sp];
  // restore board pieces by reversing structurally, then the cached scalars
  if(ty == MT_CASTLE){ int rf, rt; if(t > f){ rf = t + 1; rt = t - 1; } else { rf = t - 2; rt = t + 1; } int rc = board[rt]; delPiece(rt); putPiece(rc, rf); }
  int pc = board[t]; if(ty == MT_PROMO) pc = PAWN | (us << 3);
  delPiece(t); putPiece(pc, f);
  if(ty == MT_EP) putPiece(s.cap, t + (us == WHITE ? -8 : 8)); else if(s.cap) putPiece(s.cap, t);
  gkey = s.key; gpkey = s.pkey; castleR = s.castle; epSq = s.ep; halfm = s.half; gmg = s.mg; geg = s.eg; gphase = s.ph;
}
static void doNull(){ St& s = stk[sp++]; s.key = gkey; s.pkey = gpkey; s.castle = castleR; s.ep = epSq; s.half = halfm; s.mg = gmg; s.eg = geg; s.ph = gphase; s.cap = 0;
  if(epSq >= 0) gkey ^= ZE[epSq & 7]; epSq = -1; gkey ^= ZS; halfm++; side ^= 1; keyHist[sp] = gkey; }
static void undoNull(){ St& s = stk[--sp]; gkey = s.key; epSq = s.ep; halfm = s.half; side ^= 1; }

INLINE U64 pinnedPieces(int us){
  int ks = kingSq(us); U64 enemy = col[us ^ 1], pinned = 0;
  U64 snipers = ((rookAtt(ks, 0) & (pcs[ROOK] | pcs[QUEEN])) | (bishAtt(ks, 0) & (pcs[BISHOP] | pcs[QUEEN]))) & enemy;
  while(snipers){ int s = poplsb(snipers); U64 b = Between[ks][s] & occAll; if(b && !(b & (b - 1)) && (b & col[us])) pinned |= b; }
  return pinned;
}
INLINE bool isLegal(Move m, U64 pinned, U64 checkers){
  int f = mFrom(m), t = mTo(m), ty = mType(m), us = side, them = us ^ 1, ks = kingSq(us);
  if(ty == MT_EP){
    int capSq = t + (us == WHITE ? -8 : 8); U64 occ = (occAll ^ bit(f) ^ bit(capSq)) | bit(t);
    return !(((rookAtt(ks, occ) & (pcs[ROOK] | pcs[QUEEN])) | (bishAtt(ks, occ) & (pcs[BISHOP] | pcs[QUEEN]))) & col[them] & ~bit(capSq));
  }
  if(f == ks){ if(ty == MT_CASTLE) return true; return !(attackersTo(t, occAll ^ bit(f)) & col[them] & ~bit(t)); }
  if(checkers){ if(checkers & (checkers - 1)) return false; int cs = lsb(checkers); if(!((Between[ks][cs] | checkers) & bit(t))) return false; }
  if((pinned & bit(f)) && !(LineBB[ks][f] & bit(t))) return false;
  return true;
}
static int genMoves(Move* out, bool caps, U64 checkers){
  int n = 0, us = side, them = us ^ 1; U64 own = col[us], enemy = col[them], empty = ~occAll;
  U64 pawns = pcs[PAWN] & own, targets = caps ? enemy : ~own;
  int up = us == WHITE ? 8 : -8; U64 promoRank = us == WHITE ? RankBB[7] : RankBB[0], startThird = us == WHITE ? RankBB[2] : RankBB[5];
  if(checkers && !(checkers & (checkers - 1))){ /* single check: still generate everything; legality filters later */ }
  // pawn pushes
  U64 one = (us == WHITE ? pawns << 8 : pawns >> 8) & empty;
  U64 promoPush = one & promoRank, normPush = one & ~promoRank;
  while(promoPush){ int t = poplsb(promoPush); int f = t - up; out[n++] = mk(f, t, MT_PROMO, 3); if(!caps){ out[n++] = mk(f, t, MT_PROMO, 2); out[n++] = mk(f, t, MT_PROMO, 1); out[n++] = mk(f, t, MT_PROMO, 0); } }
  if(!caps){
    U64 np = normPush; while(np){ int t = poplsb(np); out[n++] = mk(t - up, t); }
    U64 two = (us == WHITE ? (one & startThird) << 8 : (one & startThird) >> 8) & empty;
    while(two){ int t = poplsb(two); out[n++] = mk(t - 2*up, t); }
  }
  // pawn captures
  for(int d = 0; d < 2; d++){
    U64 cp; if(us == WHITE) cp = (d == 0 ? (pawns & ~FileBB[0]) << 7 : (pawns & ~FileBB[7]) << 9) & enemy; else cp = (d == 0 ? (pawns & ~FileBB[7]) >> 7 : (pawns & ~FileBB[0]) >> 9) & enemy;
    int delta = us == WHITE ? (d == 0 ? 7 : 9) : (d == 0 ? -7 : -9);
    U64 pc = cp & promoRank, nc = cp & ~promoRank;
    while(pc){ int t = poplsb(pc); int f = t - delta; out[n++] = mk(f, t, MT_PROMO, 3); if(!caps){ out[n++] = mk(f, t, MT_PROMO, 2); out[n++] = mk(f, t, MT_PROMO, 1); out[n++] = mk(f, t, MT_PROMO, 0); } }
    while(nc){ int t = poplsb(nc); out[n++] = mk(t - delta, t); }
  }
  if(epSq >= 0){ U64 att = PawnAtt[them][epSq] & pawns; while(att){ int f = poplsb(att); out[n++] = mk(f, epSq, MT_EP); } }
  // pieces
  U64 b = pcs[KNIGHT] & own; while(b){ int f = poplsb(b); U64 a = KnightAtt[f] & targets; while(a){ int t = poplsb(a); out[n++] = mk(f, t); } }
  b = pcs[BISHOP] & own; while(b){ int f = poplsb(b); U64 a = bishAtt(f, occAll) & targets; while(a){ int t = poplsb(a); out[n++] = mk(f, t); } }
  b = pcs[ROOK] & own; while(b){ int f = poplsb(b); U64 a = rookAtt(f, occAll) & targets; while(a){ int t = poplsb(a); out[n++] = mk(f, t); } }
  b = pcs[QUEEN] & own; while(b){ int f = poplsb(b); U64 a = queenAtt(f, occAll) & targets; while(a){ int t = poplsb(a); out[n++] = mk(f, t); } }
  { int f = kingSq(us); U64 a = KingAtt[f] & targets; while(a){ int t = poplsb(a); out[n++] = mk(f, t); } }
  if(!caps && castleR && !checkers){
    int ks = us == WHITE ? 4 : 60;
    if(us == WHITE){
      if((castleR & 1) && !(occAll & (bit(5) | bit(6))) && board[7] == 4 && !attackedBy(5, them) && !attackedBy(6, them)) out[n++] = mk(ks, 6, MT_CASTLE);
      if((castleR & 2) && !(occAll & (bit(1) | bit(2) | bit(3))) && board[0] == 4 && !attackedBy(3, them) && !attackedBy(2, them)) out[n++] = mk(ks, 2, MT_CASTLE);
    } else {
      if((castleR & 4) && !(occAll & (bit(61) | bit(62))) && board[63] == 12 && !attackedBy(61, them) && !attackedBy(62, them)) out[n++] = mk(ks, 62, MT_CASTLE);
      if((castleR & 8) && !(occAll & (bit(57) | bit(58) | bit(59))) && board[56] == 12 && !attackedBy(59, them) && !attackedBy(58, them)) out[n++] = mk(ks, 58, MT_CASTLE);
    }
  }
  return n;
}
static U64 perft(int d){
  U64 checkers = attackersTo(kingSq(side), occAll) & col[side ^ 1], pinned = pinnedPieces(side), cnt = 0; Move mv[256]; int n = genMoves(mv, false, checkers);
  for(int i = 0; i < n; i++){ if(!isLegal(mv[i], pinned, checkers)) continue; if(d <= 1) cnt++; else { doMove(mv[i]); cnt += perft(d - 1); undoMove(mv[i]); } }
  return cnt;
}

/* ---------- SEE ---------- */
static bool seeGE(Move m, int thr){
  if(mType(m) != MT_NORMAL) return thr <= 0;
  int f = mFrom(m), t = mTo(m); int swap = SV[board[t] & 7] - thr; if(swap < 0) return false;
  swap = SV[board[f] & 7] - swap; if(swap <= 0) return true;
  U64 occ = occAll ^ bit(f) ^ bit(t), att = attackersTo(t, occ) & occ, b; int stm = side, res = 1;
  while(true){
    stm ^= 1; att &= occ; U64 sa = att & col[stm]; if(!sa) break; res ^= 1;
    if((b = sa & pcs[PAWN])){ swap = SV[1] - swap; if(swap < res) break; occ ^= b & -b; att |= bishAtt(t, occ) & (pcs[BISHOP] | pcs[QUEEN]); }
    else if((b = sa & pcs[KNIGHT])){ swap = SV[2] - swap; if(swap < res) break; occ ^= b & -b; }
    else if((b = sa & pcs[BISHOP])){ swap = SV[3] - swap; if(swap < res) break; occ ^= b & -b; att |= bishAtt(t, occ) & (pcs[BISHOP] | pcs[QUEEN]); }
    else if((b = sa & pcs[ROOK])){ swap = SV[4] - swap; if(swap < res) break; occ ^= b & -b; att |= rookAtt(t, occ) & (pcs[ROOK] | pcs[QUEEN]); }
    else if((b = sa & pcs[QUEEN])){ swap = SV[5] - swap; if(swap < res) break; occ ^= b & -b; att |= (bishAtt(t, occ) & (pcs[BISHOP] | pcs[QUEEN])) | (rookAtt(t, occ) & (pcs[ROOK] | pcs[QUEEN])); }
    else return (att & ~col[stm]) ? (res ^ 1) : res;
  }
  return res != 0;
}

/* ---------- evaluation ---------- */
struct PawnEntry { U64 key; int mg, eg; U64 passed[2], att[2]; };
static const int PCN = 1 << 14; static PawnEntry pawnCache[PCN];
static void pawnCacheClear(){ for(int i = 0; i < PCN; i++) pawnCache[i].key = 0xFFFFFFFFFFFFFFFFULL; }
static PawnEntry* probePawn(){
  PawnEntry* e = &pawnCache[(gpkey ^ (gpkey >> 20)) & (PCN - 1)]; if(e->key == gpkey) return e;
  e->key = gpkey; int mg = 0, eg = 0; U64 pp[2] = {pcs[PAWN] & col[WHITE], pcs[PAWN] & col[BLACK]};
  for(int c = 0; c < 2; c++){
    int sg = c == WHITE ? 1 : -1, ec = c ^ 1; U64 own = pp[c], enemy = pp[ec], b = own, att = 0, passed = 0;
    while(b){ int s = poplsb(b); att |= PawnAtt[c][s]; int rr = c == WHITE ? rankOf(s) : 7 - rankOf(s), f = fileOf(s);
      bool isolated = !(own & AdjFiles[f]);
      if(isolated){ mg -= sg*PS[P_ISO_MG]; eg -= sg*PS[P_ISO_EG]; }
      else {
        if(own & PawnAtt[ec][s]){ mg += sg*(PS[P_SUP] + rr); eg += sg*(rr >> 1); }
        if(own & AdjSameRank[s]){ mg += sg*(PS[P_PHA] + rr); eg += sg*(2 + rr); }
      }
      if(own & FileBehind[c][s]){ mg -= sg*PS[P_DBL_MG]; eg -= sg*PS[P_DBL_EG]; }
      if(!(enemy & PassedMask[c][s]) && !(own & FileBehind[ec][s] & ~0ULL & 0)){ passed |= bit(s); mg += sg*(rr >= 2 && rr <= 6 ? PS[P_PPB2 + rr - 2] : 0); eg += sg*(rr >= 2 && rr <= 6 ? PS[P_PPE2 + rr - 2] : 0); }
    }
    e->att[c] = att; e->passed[c] = passed;
  }
  e->mg = mg; e->eg = eg; return e;
}
static int PPBv(int rr){ return rr >= 2 && rr <= 6 ? PS[P_PPB2 + rr - 2] : 0; }
static int evaluate(){
  int mg = gmg, eg = geg, ph = gphase > 24 ? 24 : gphase;
  PawnEntry* pe = probePawn(); mg += pe->mg; eg += pe->eg;
  U64 pw[2] = {pcs[PAWN] & col[WHITE], pcs[PAWN] & col[BLACK]}, allPawns = pw[0] | pw[1];
  int npm[2] = {0, 0};
  for(int c = 0; c < 2; c++){
    int sg = c == WHITE ? 1 : -1, e = c ^ 1, eks = kingSq(e), oks = kingSq(c); U64 own = col[c], ring = KZ[e][eks], safe = ~(own | pe->att[e]);
    int units = 0, att = 0;
    // passed pawns: free path and king distance
    U64 pp = pe->passed[c];
    while(pp){ int s = poplsb(pp); int rr = c == WHITE ? rankOf(s) : 7 - rankOf(s), fs = s + (c == WHITE ? 8 : -8), pb = 0, pev = 0;
      if(!(occAll & bit(fs))){ pev += rr*PS[P_PFREE]; if(!(pe->att[e] & bit(fs))) pb += rr*PS[P_PSAFE]; } else { pb -= rr*PS[P_PBLK_MG]; pev -= rr*PS[P_PBLK_EG]; }
      if(rr > 2) pev += ((Dist[eks][fs]*PS[P_KD_OPP] - Dist[oks][fs]*PS[P_KD_OWN]) * (rr - 2)) >> 1;
      mg += sg*pb; eg += sg*pev; }
    // knights
    U64 b = pcs[KNIGHT] & own; npm[c] += popcnt(b)*SV[2];
    while(b){ int s = poplsb(b); U64 a = KnightAtt[s]; int cnt = popcnt(a & safe); U64 r = a & ~own & ring; if(r){ units += popcnt(r)*PS[P_KAW_N]; att++; }
      mg += sg*(cnt - PS[P_MOBB_N])*PS[P_MOBW_N]; eg += sg*(cnt - PS[P_MOBB_N])*PS[P_MOBE_N];
      int rr = c == WHITE ? rankOf(s) : 7 - rankOf(s);
      if(rr >= 3 && rr <= 5 && (pe->att[c] & bit(s)) && !(pw[e] & AdjAhead[c][s])){ mg += sg*PS[P_OUT_MG]; eg += sg*PS[P_OUT_EG]; }
      if(pe->att[e] & bit(s)){ mg -= sg*PS[P_PATT_MG]; eg -= sg*PS[P_PATT_EG]; } }
    // bishops
    b = pcs[BISHOP] & own; int nb = popcnt(b); npm[c] += nb*SV[3]; if(nb >= 2){ mg += sg*PS[P_BP_MG]; eg += sg*PS[P_BP_EG]; }
    while(b){ int s = poplsb(b); U64 a = bishAtt(s, occAll); int cnt = popcnt(a & safe); U64 r = a & ~own & ring; if(r){ units += popcnt(r)*PS[P_KAW_B]; att++; }
      mg += sg*(cnt - PS[P_MOBB_B])*PS[P_MOBW_B]; eg += sg*(cnt - PS[P_MOBB_B])*PS[P_MOBE_B];
      if(pe->att[e] & bit(s)){ mg -= sg*PS[P_PATT_MG]; eg -= sg*PS[P_PATT_EG]; } }
    // rooks
    b = pcs[ROOK] & own; npm[c] += popcnt(b)*SV[4];
    while(b){ int s = poplsb(b); U64 a = rookAtt(s, occAll); int cnt = popcnt(a & safe); U64 r = a & ~own & ring; if(r){ units += popcnt(r)*PS[P_KAW_R]; att++; }
      mg += sg*(cnt - PS[P_MOBB_R])*PS[P_MOBW_R]; eg += sg*(cnt - PS[P_MOBB_R])*PS[P_MOBE_R];
      U64 fb = FileBB[fileOf(s)];
      if(!(pw[c] & fb)){ if(!(pw[e] & fb)){ mg += sg*PS[P_ROPEN_MG]; eg += sg*PS[P_ROPEN_EG]; } else { mg += sg*PS[P_RSEMI_MG]; eg += sg*PS[P_RSEMI_EG]; } }
      if((c == WHITE ? rankOf(s) == 6 : rankOf(s) == 1) && (c == WHITE ? rankOf(eks) == 7 : rankOf(eks) == 0)){ mg += sg*PS[P_R7_MG]; eg += sg*PS[P_R7_EG]; }
      if(pe->att[e] & bit(s)){ mg -= sg*PS[P_PATT_MG]; eg -= sg*PS[P_PATT_EG]; } }
    // queens
    b = pcs[QUEEN] & own; int nq = popcnt(b); npm[c] += nq*SV[5];
    while(b){ int s = poplsb(b); U64 a = bishAtt(s, occAll) | rookAtt(s, occAll); int cnt = popcnt(a & safe); U64 r = a & ~own & ring; if(r){ units += popcnt(r)*PS[P_KAW_Q]; att++; }
      mg += sg*(cnt - PS[P_MOBB_Q])*PS[P_MOBW_Q]; eg += sg*(cnt - PS[P_MOBB_Q])*PS[P_MOBE_Q];
      if(pe->att[e] & bit(s)){ mg -= sg*PS[P_PATT_MG]; eg -= sg*PS[P_PATT_EG]; } }
    if(att >= 2 || (att >= 1 && nq > 0)){ int kv = KSTAB[units > 199 ? 199 : units]; mg += sg*kv; eg += sg*((kv*PS[P_KS_EG]) >> 4); }
  }
  if(ph >= 6){
    for(int c = 0; c < 2; c++){
      int sg = c == WHITE ? 1 : -1, k = kingSq(c), kr = c == WHITE ? rankOf(k) : 7 - rankOf(k), kf = fileOf(k), sh = 0;
      if(kr <= 1){
        for(int f = kf > 0 ? kf - 1 : 0; f <= (kf < 7 ? kf + 1 : 7); f++){
          U64 fp = pw[c] & FileBB[f]; int best = 99;
          if(fp){ U64 q = fp; while(q){ int s = poplsb(q); int rr = c == WHITE ? rankOf(s) : 7 - rankOf(s); if(rr < best) best = rr; } }
          if(best == 1) sh += PS[P_SH1]; else if(best == 2) sh += PS[P_SH2]; else if(best == 3) sh += PS[P_SH3]; else { sh -= PS[P_SHMISS]; if(!(pw[c ^ 1] & FileBB[f])) sh -= PS[P_SHOPEN]; }
        }
        mg += sg*sh;
      }
    }
  }
  int score = (mg*ph + eg*(24 - ph)) / 24;
  if(ph < 14){
    int wp = popcnt(pw[0]), bp = popcnt(pw[1]);
    if(score > 0 && wp == 0 && npm[0] - npm[1] <= 340) score >>= 3;
    else if(score < 0 && bp == 0 && npm[1] - npm[0] <= 340) score >>= 3;
    else if(popcnt(pcs[BISHOP] & col[0]) == 1 && popcnt(pcs[BISHOP] & col[1]) == 1 && npm[0] == npm[1] && !(pcs[ROOK] | pcs[QUEEN] | pcs[KNIGHT])){
      int bw = lsb(pcs[BISHOP] & col[0]), bb = lsb(pcs[BISHOP] & col[1]);
      if((((rankOf(bw) + fileOf(bw)) & 1) != ((rankOf(bb) + fileOf(bb)) & 1))) score = (score*3) >> 2;
    }
    if(score > 300 && !(col[1] & ~pcs[KING])){ int lk = kingSq(1), wk = kingSq(0); int cd = (2*rankOf(lk) - 7 < 0 ? 7 - 2*rankOf(lk) : 2*rankOf(lk) - 7) + (2*fileOf(lk) - 7 < 0 ? 7 - 2*fileOf(lk) : 2*fileOf(lk) - 7); score += 8*cd + 4*(14 - Dist[lk][wk]); }
    else if(score < -300 && !(col[0] & ~pcs[KING])){ int lk = kingSq(0), bk = kingSq(1); int cd = (2*rankOf(lk) - 7 < 0 ? 7 - 2*rankOf(lk) : 2*rankOf(lk) - 7) + (2*fileOf(lk) - 7 < 0 ? 7 - 2*fileOf(lk) : 2*fileOf(lk) - 7); score -= 8*cd + 4*(14 - Dist[lk][bk]); }
  }
  return side == WHITE ? score + PS[P_TEMPO] : -score + PS[P_TEMPO];
}
static bool insufficient(){
  if(pcs[PAWN] | pcs[ROOK] | pcs[QUEEN]) return false;
  int minors = popcnt(pcs[KNIGHT] | pcs[BISHOP]); if(minors <= 1) return true;
  if(!pcs[KNIGHT] && popcnt(pcs[BISHOP] & col[0]) == 1 && popcnt(pcs[BISHOP] & col[1]) == 1){ int a = lsb(pcs[BISHOP] & col[0]), b = lsb(pcs[BISHOP] & col[1]); return (((rankOf(a) + fileOf(a)) & 1) == ((rankOf(b) + fileOf(b)) & 1)); }
  return false;
}

/* ---------- transposition table ---------- */
struct TTE { U32 key; U16 move; S16 score; S16 ev; S8 depth; U8 fa; };   // 12 bytes -> padded to 12
static const int TTBITS = 21, TTN = 1 << TTBITS, TTMASK = TTN - 1;
static TTE ttab[TTN]; static int ttAge = 0;
static void ttClear(){ zero(ttab, sizeof(ttab)); ttAge = 0; }
INLINE int scoreToTT(int v, int ply){ return v >= MATE_IN_MAX ? v + ply : v <= -MATE_IN_MAX ? v - ply : v; }
INLINE int scoreFromTT(int v, int ply){ return v >= MATE_IN_MAX ? v - ply : v <= -MATE_IN_MAX ? v + ply : v; }
INLINE void ttStore(int depth, int v, int flag, Move mv, int ply, int sev){
  TTE& e = ttab[gkey & TTMASK]; U32 k = (U32)(gkey >> 32);
  if(e.fa != 0 && e.key == k){ if(!mv) mv = e.move; }
  else if(e.fa != 0 && (e.fa >> 2) == ttAge && e.depth > depth + 2 && flag != 3) return;
  e.key = k; e.move = mv; e.score = (S16)scoreToTT(v, ply); e.depth = (S8)depth; e.fa = (U8)((ttAge << 2) | flag); e.ev = (S16)sev;
}

/* ---------- search ---------- */
static bool TTOFF = false, stopFlag = false, nullOK = true; static S64 nodes = 0; static double tStart = 0, tHard = 0; static int qmax = 99, rootHp = 0;
static Move killers[MAXPLY + 8][2]; static S32 hist[2][4096]; static Move cmv[1024]; static S16 chist[1 << 20];
static int stCtx[MAXPLY + 16], sEval[MAXPLY + 16]; static Move stMove[MAXPLY + 16];
static int pvLen[MAXPLY + 16]; static Move pvT[MAXPLY + 16][MAXPLY + 16];
static const int ROWS = 2*MAXPLY + 80; static Move mvRow[ROWS][256]; static S32 scRow[ROWS][256]; static Move qlRow[ROWS][64];
static int LMRT[64][64], LMPT[2][10];
static struct Opt { double soft = 0.5, hard = 0.92; } OPT;
static void initSearchTables(){
  for(int d = 1; d < 64; d++) for(int m = 1; m < 64; m++) LMRT[d][m] = (int)(0.55 + plog(d)*plog(m)/2.2);
  for(int d = 0; d < 10; d++){ LMPT[0][d] = 3 + d*d; LMPT[1][d] = 5 + 2*d*d; }
}
INLINE int ctxOf(Move m){ return ((board[mTo(m)] & 15) << 6) | mTo(m); }   // call AFTER the move is made (piece sits on `to`)
INLINE int ctxBefore(Move m){ int pc = board[mFrom(m)]; return ((pc & 15) << 6) | mTo(m); }
INLINE void checkTime(){ if(px_now() - tStart >= tHard) stopFlag = true; }
INLINE int histBonus(int h, int bonus){ return h + bonus - ((h*(bonus < 0 ? -bonus : bonus)) >> 14); }
INLINE bool isRep(){
  int hp = sp; int lim = hp - halfm; if(lim < 0) lim = 0; int cnt = 0;
  for(int i = hp - 4; i >= lim; i -= 2){ if(keyHist[i] == gkey){ if(i >= rootHp) return true; if(++cnt >= 2) return true; } }
  return false;
}
INLINE bool hasNonPawn(int c){ return (col[c] & ~(pcs[PAWN] | pcs[KING])) != 0; }
static int lazyMargin = 330; static bool lazyUsed = false;
INLINE int lazyEval(int alpha, int beta){
  int ph = gphase > 24 ? 24 : gphase, base = (gmg*ph + geg*(24 - ph)) / 24, sc = side == WHITE ? base + PS[P_TEMPO] : -base + PS[P_TEMPO];
  if(sc - lazyMargin >= beta || sc + lazyMargin <= alpha){ lazyUsed = true; return sc; }
  lazyUsed = false; return evaluate();
}
static void scoreMoves(Move* mv, S32* sc, int n, int ply, Move ttMove, bool qs){
  Move k1 = killers[ply][0], k2 = killers[ply][1]; int pc1 = ply >= 1 ? stCtx[ply - 1] : 0, pc2 = ply >= 2 ? stCtx[ply - 2] : 0, cm = 0, us = side;
  if(!qs && pc1) cm = cmv[pc1 & 1023];
  int h1 = pc1 ? pc1 << 10 : -1, h2 = pc2 ? pc2 << 10 : -1;
  for(int i = 0; i < n; i++){
    Move m = mv[i]; int s, ty = mType(m), t = mTo(m), f = mFrom(m);
    int cap = ty == MT_EP ? 1 : (board[t] ? board[t] & 7 : 0);
    if(m == ttMove) s = 1000000000;
    else if(ty == MT_PROMO){ s = mPromo(m) == 5 ? 1900000 + (cap ? SV[cap] : 0) : -400000; }
    else if(cap){ int vv = SV[cap], av = SV[board[f] & 7]; if(av <= vv || seeGE(m, 0)) s = 1000000 + vv*16 - (av >> 4); else s = -300000 + vv*16 - (av >> 4); }
    else if(m == k1) s = 900000; else if(m == k2) s = 890000; else if(m == cm) s = 880000;
    else { int ctx = ((board[f] & 15) << 6) | t; s = hist[us][m & 4095]; if(h1 >= 0) s += chist[h1 | ctx]; if(h2 >= 0) s += chist[h2 | ctx] >> 1; }
    sc[i] = s;
  }
}
INLINE Move pickMove(Move* mv, S32* sc, int i, int n){
  int bi = i, bs = sc[i]; for(int j = i + 1; j < n; j++) if(sc[j] > bs){ bs = sc[j]; bi = j; }
  if(bi != i){ Move tm = mv[i]; mv[i] = mv[bi]; mv[bi] = tm; S32 ts = sc[i]; sc[i] = sc[bi]; sc[bi] = ts; }
  return mv[i];
}
static int qsearch(int alpha, int beta, int ply, int qd){
  nodes++; if((nodes & 1023) == 0) checkTime(); if(stopFlag) return 0;
  pvLen[ply] = ply;
  if(ply >= MAXPLY) return evaluate();
  if(halfm >= 100 || insufficient() || isRep()) return 0;
  int us = side; U64 checkers = attackersTo(kingSq(us), occAll) & col[us ^ 1]; bool inChk = checkers != 0;
  TTE* te = &ttab[gkey & TTMASK]; Move ttMove = 0; int cev = NONE; bool lz = false;
  if(!TTOFF && te->fa != 0 && te->key == (U32)(gkey >> 32)){
    int tf = te->fa & 3, tv = scoreFromTT(te->score, ply); ttMove = te->move; cev = te->ev;
    if(tf == 3 || (tf == 2 && tv >= beta) || (tf == 1 && tv <= alpha)) return tv;
  }
  int best, ev;
  if(inChk){ best = -MATE + ply; ev = NONE; }
  else {
    if(cev != NONE) ev = cev; else { ev = lazyEval(alpha, beta); lz = lazyUsed; }
    best = ev; if(qd >= qmax) return ev; if(best >= beta) return best; if(alpha < best) alpha = best;
  }
  Move* mv = mvRow[ply]; S32* sc = scRow[ply]; int n = genMoves(mv, !inChk, checkers); U64 pinned = pinnedPieces(us);
  scoreMoves(mv, sc, n, ply, ttMove, true);
  int legal = 0, origAlpha = alpha; Move bestMove = 0;
  for(int i = 0; i < n; i++){
    Move m = pickMove(mv, sc, i, n);
    if(!isLegal(m, pinned, checkers)) continue;
    if(!inChk){
      int ty = mType(m), cap = ty == MT_EP ? 1 : (board[mTo(m)] & 7);
      if(ty != MT_PROMO && ev + 150 + SV[cap] <= alpha) continue;
      if(sc[i] < 0) continue;
    }
    doMove(m); legal++;
    int v = -qsearch(-beta, -alpha, ply + 1, qd + 1);
    undoMove(m);
    if(stopFlag) return 0;
    if(v > best){ best = v; bestMove = m; if(v > alpha){ alpha = v; if(v >= beta) break; } }
  }
  if(inChk && legal == 0) return -MATE + ply;
  if(!TTOFF) ttStore(0, best, best >= beta ? 2 : best > origAlpha ? 3 : 1, bestMove, ply, (lz || inChk) ? NONE : ev);
  return best;
}
static int search(int alpha, int beta, int depth, int ply, bool cut, Move excl){
  bool isPV = (beta - alpha) > 1; int us = side; U64 checkers = attackersTo(kingSq(us), occAll) & col[us ^ 1]; bool inChk = checkers != 0;
  pvLen[ply] = ply;
  if(depth <= 0){ if(inChk) depth = 1; else return qsearch(alpha, beta, ply, 0); }
  nodes++; if((nodes & 1023) == 0) checkTime(); if(stopFlag) return 0;
  bool root = ply == 0;
  if(!root){
    if(halfm >= 100 || insufficient() || isRep()) return 0;
    if(ply >= MAXPLY) return inChk ? 0 : evaluate();
    int ra = alpha > -MATE + ply ? alpha : -MATE + ply, rb = beta < MATE - ply - 1 ? beta : MATE - ply - 1; if(ra >= rb) return ra; alpha = ra; beta = rb;
  }
  TTE* te = &ttab[gkey & TTMASK]; Move ttMove = 0; int ttScore = 0, ttDepth = -1, ttFlag = 0, ttEvC = NONE;
  if(te->fa != 0 && te->key == (U32)(gkey >> 32)){
    ttFlag = te->fa & 3; ttScore = scoreFromTT(te->score, ply); ttDepth = te->depth; ttMove = te->move; ttEvC = te->ev;
    if(!isPV && excl == 0 && ttDepth >= depth && halfm < 90 && (ttFlag == 3 || (ttFlag == 2 && ttScore >= beta) || (ttFlag == 1 && ttScore <= alpha))) return ttScore;
  }
  int ev, rawEv = NONE; bool improving = false;
  if(inChk){ ev = NONE; sEval[ply] = NONE; }
  else {
    rawEv = (ttFlag != 0 && ttEvC != NONE) ? ttEvC : evaluate(); ev = rawEv;
    if(ttFlag != 0 && (ttFlag == 3 || (ttFlag == 2 && ttScore > ev) || (ttFlag == 1 && ttScore < ev))) ev = ttScore;
    sEval[ply] = ev; improving = ply >= 2 && sEval[ply - 2] != NONE && ev > sEval[ply - 2];
  }
  bool npm = hasNonPawn(us); int v;
  if(!isPV && !inChk && excl == 0){
    if(depth <= 2 && ev + 240 + 150*depth <= alpha){ v = qsearch(alpha - 1, alpha, ply, 0); if(v < alpha) return v; }
    if(depth <= 7 && ev - (80*depth - (improving ? 55 : 0)) >= beta && ev < MATE_IN_MAX) return ev;
    if(depth >= 3 && ev >= beta && npm && nullOK && ply >= 1 && stMove[ply - 1] != 0xFFFF && beta > -MATE_IN_MAX){
      int R = 3 + depth/4 + ((ev - beta)/170 < 3 ? (ev - beta)/170 : 3);
      stMove[ply] = 0xFFFF; stCtx[ply] = 0; doNull(); v = -search(-beta, -beta + 1, depth - 1 - R, ply + 1, !cut, 0); undoNull();
      if(stopFlag) return 0;
      if(v >= beta){ if(v >= MATE_IN_MAX) v = beta; if(depth < 12) return v;
        nullOK = false; int v2 = search(beta - 1, beta, depth - 1 - R, ply, false, 0); nullOK = true; if(stopFlag) return 0; if(v2 >= beta) return v; }
    }
    if(depth >= 6 && (beta < MATE_IN_MAX && beta > -MATE_IN_MAX)){
      int pb = beta + 140; Move* pm = mvRow[ply]; S32* ps = scRow[ply]; int pn = genMoves(pm, true, checkers); U64 pinned = pinnedPieces(us);
      scoreMoves(pm, ps, pn, ply, ttMove, true);
      for(int i = 0; i < pn; i++){
        Move m = pickMove(pm, ps, i, pn); if(ps[i] < 0) break; if(!isLegal(m, pinned, checkers)) continue; if(!seeGE(m, pb - ev)) continue;
        int cx = ctxBefore(m); doMove(m); stMove[ply] = m; stCtx[ply] = cx;
        v = -qsearch(-pb, -pb + 1, ply + 1, 0); if(v >= pb) v = -search(-pb, -pb + 1, depth - 4, ply + 1, !cut, 0);
        undoMove(m); if(stopFlag) return 0;
        if(v >= pb){ ttStore(depth - 3, v, 2, m, ply, rawEv); return v; }
      }
    }
  }
  if(depth >= 4 && ttMove == 0 && (isPV || cut) && !inChk) depth--;
  int row = excl ? ply + MAXPLY : ply; Move* mv = mvRow[row]; S32* sc = scRow[row]; Move* ql = qlRow[row];
  int n = genMoves(mv, false, checkers); U64 pinned = pinnedPieces(us);
  scoreMoves(mv, sc, n, ply, ttMove, false);
  int best = -INF, origAlpha = alpha, legal = 0, qn = 0; Move bestMove = 0; bool skipQuiets = false;
  for(int i = 0; i < n; i++){
    Move m = pickMove(mv, sc, i, n);
    if(m == excl) continue;
    if(!isLegal(m, pinned, checkers)) continue;
    int ty = mType(m); bool cap = board[mTo(m)] != 0 || ty == MT_EP, promo = ty == MT_PROMO, quiet = !cap && !promo; int msc = sc[i];
    if(!root && best > -MATE_IN_MAX && npm){
      if(quiet){
        if(skipQuiets) continue;
        if(!inChk && depth <= 8 && legal >= LMPT[improving ? 1 : 0][depth > 9 ? 9 : depth] + (isPV ? 3 : 0)){ skipQuiets = true; continue; }
        int ld = depth - LMRT[depth < 64 ? depth : 63][legal < 63 ? legal : 63];
        if(!inChk && ld <= 6 && ev != NONE && ev + 80 + 95*(ld < 0 ? 0 : ld) <= alpha){ skipQuiets = true; continue; }
        if(depth <= 3 && msc < -3000*depth && msc < 800000) continue;
        if(depth <= 8 && !seeGE(m, -28*depth*depth)) continue;
      } else if(cap && depth <= 6 && msc < 0 && !seeGE(m, -80*depth)) continue;
    }
    int ext = 0;
    if(!root && depth >= 7 && m == ttMove && excl == 0 && ttDepth >= depth - 3 && (ttFlag & 2) && (ttScore < MATE_IN_MAX && ttScore > -MATE_IN_MAX)){
      int sb = ttScore - 2*depth;
      int sv = search(sb - 1, sb, (depth - 1) >> 1, ply, cut, m); if(stopFlag) return 0;
      if(sv < sb){ ext = 1; if(!isPV && sv < sb - 25) ext = 2; } else if(sb >= beta) return sb; else if(ttScore >= beta) ext = -1;
    }
    int cx = ctxBefore(m); int hkey = m & 4095;
    doMove(m); legal++; stMove[ply] = m; stCtx[ply] = cx;
    bool chk = attackersTo(kingSq(side), occAll) & col[side ^ 1];
    if(chk && ext < 1) ext = 1;
    int nd = depth - 1 + ext;
    if(depth >= 3 && legal > 1 && (quiet || msc < 0)){
      int r = LMRT[depth < 64 ? depth : 63][legal < 63 ? legal : 63];
      if(!isPV) r++; if(cut) r++; if(!improving) r++; if(chk) r--;
      if(quiet){ r -= hist[us][hkey] / 6000; if(m == killers[ply][0] || m == killers[ply][1]) r--; }
      if(r < 0) r = 0; if(r > nd - 1) r = nd - 1; if(r < 0) r = 0;
      v = -search(-alpha - 1, -alpha, nd - r, ply + 1, true, 0);
      if(v > alpha && r > 0) v = -search(-alpha - 1, -alpha, nd, ply + 1, !cut, 0);
    } else if(!isPV || legal > 1) v = -search(-alpha - 1, -alpha, nd, ply + 1, !cut, 0);
    else v = alpha + 1;
    if(isPV && (legal == 1 || v > alpha)) v = -search(-beta, -alpha, nd, ply + 1, false, 0);
    undoMove(m);
    if(stopFlag) return 0;
    if(v > best){
      best = v; bestMove = m;
      if(v > alpha){
        alpha = v;
        if(isPV){ pvT[ply][ply] = m; int nl = pvLen[ply + 1]; for(int k = ply + 1; k < nl; k++) pvT[ply][k] = pvT[ply + 1][k]; pvLen[ply] = nl; }
        if(v >= beta){
          if(quiet){
            if(killers[ply][0] != m){ killers[ply][1] = killers[ply][0]; killers[ply][0] = m; }
            int bonus = depth*depth + 24*depth; if(bonus > 1800) bonus = 1800;
            int p1 = ply >= 1 ? stCtx[ply - 1] : 0, p2 = ply >= 2 ? stCtx[ply - 2] : 0;
            hist[us][hkey] = histBonus(hist[us][hkey], bonus);
            if(p1){ cmv[p1 & 1023] = m; chist[(p1 << 10) | cx] = (S16)histBonus(chist[(p1 << 10) | cx], bonus); }
            if(p2) chist[(p2 << 10) | cx] = (S16)histBonus(chist[(p2 << 10) | cx], bonus);
            for(int k = 0; k < qn; k++){ Move q = ql[k]; int qc = ((board[mFrom(q)] & 15) << 6) | mTo(q); int qk = q & 4095;
              hist[us][qk] = histBonus(hist[us][qk], -bonus);
              if(p1) chist[(p1 << 10) | qc] = (S16)histBonus(chist[(p1 << 10) | qc], -bonus);
              if(p2) chist[(p2 << 10) | qc] = (S16)histBonus(chist[(p2 << 10) | qc], -bonus); }
          }
          break;
        }
      }
    }
    if(quiet && qn < 63) ql[qn++] = m;
  }
  if(legal == 0){ if(excl) return alpha; return inChk ? -MATE + ply : 0; }
  if(excl == 0 && !stopFlag) ttStore(depth, best, best >= beta ? 2 : best > origAlpha ? 3 : 1, bestMove, ply, rawEv);
  return best;
}

/* ---------- drivers ---------- */
static int legalList(Move* out){
  Move mv[256]; U64 checkers = attackersTo(kingSq(side), occAll) & col[side ^ 1], pinned = pinnedPieces(side); int n = genMoves(mv, false, checkers), k = 0;
  for(int i = 0; i < n; i++) if(isLegal(mv[i], pinned, checkers)) out[k++] = mv[i];
  return k;
}
static void resetSearch(){
  zero(killers, sizeof(killers)); zero(stMove, sizeof(stMove)); zero(stCtx, sizeof(stCtx)); zero(cmv, sizeof(cmv));
  nodes = 0; stopFlag = false; nullOK = true; qmax = 99; ttAge = (ttAge + 1) & 63;
  for(int c = 0; c < 2; c++) for(int i = 0; i < 4096; i++) hist[c][i] >>= 1;
}
struct Result { Move move; int score, depth; };
static Result think(int maxDepth, double softMs, double hardMs){
  tStart = px_now(); tHard = hardMs; stopFlag = false; Move legal[256]; int nl = legalList(legal); Result res; res.move = legal[0]; res.score = 0; res.depth = 0;
  int prev = 0, stable = 0;
  for(int d = 1; d <= maxDepth; d++){
    int alpha, beta, delta = 0, sc;
    if(d >= 5){ delta = 12; alpha = prev - delta < -INF ? -INF : prev - delta; beta = prev + delta > INF ? INF : prev + delta; } else { alpha = -INF; beta = INF; }
    while(true){
      sc = search(alpha, beta, d, 0, false, 0); if(stopFlag) break;
      if(sc <= alpha){ beta = (alpha + beta) >> 1; alpha = sc - delta < -INF ? -INF : sc - delta; delta += (delta >> 1) + 4; }
      else if(sc >= beta){ beta = sc + delta > INF ? INF : sc + delta; delta += (delta >> 1) + 4; if(pvLen[0] > 0 && pvT[0][0]) res.move = pvT[0][0]; }
      else break;
    }
    if(stopFlag) break;
    if(pvLen[0] > 0 && pvT[0][0]){ if(pvT[0][0] == res.move) stable++; else stable = 0; res.move = pvT[0][0]; }
    res.score = sc; res.depth = d; double el = px_now() - tStart;
    double fac = stable >= 5 ? 0.55 : stable >= 3 ? 0.75 : stable >= 1 ? 0.95 : 1.25; if(d >= 6 && sc < prev - 35) fac *= 1.35; prev = sc;
    if(el >= softMs*fac) break;
    if((sc >= MATE - d || sc <= -MATE + d) && d >= 5) break;
  }
  (void)nl; return res;
}
static int styleBonus(Move m, int style){
  if(!style) return 0; int us = side, b = 0; bool cap = board[mTo(m)] != 0 || mType(m) == MT_EP; int to = mTo(m);
  doMove(m); bool gives = attackedBy(kingSq(side), us);
  if(style == 1){ if(cap) b += 45; if(gives) b += 30; } else if(style == 2){ if(cap) b += 25; if(gives) b += 50; }
  else if(style == 3){ if(attackedBy(to, side) && !attackedBy(to, us)) b -= 60; if(!cap) b += 10; }
  undoMove(m); return b;
}
struct SkillCfg { int depth, qd; double ms, T, oops, mate; };
static int skillScores[256]; static Move skillMoves[256]; static int skillN, skillDepth;
static void skillSearch(const SkillCfg& cfg){
  skillN = legalList(skillMoves); tStart = px_now(); tHard = cfg.ms; stopFlag = false; qmax = cfg.qd;
  double T = cfg.T < 1 ? 1 : cfg.T; int margin = (int)(4*T + 60); int order[256], cur[256]; for(int i = 0; i < skillN; i++){ order[i] = i; skillScores[i] = -3000; } skillDepth = 0; bool have = false;
  for(int d = 1; d <= cfg.depth; d++){
    int top = -INF; bool complete = true; for(int i = 0; i < skillN; i++) cur[i] = -3000;
    for(int oi = 0; oi < skillN; oi++){
      int idx = order[oi]; Move m = skillMoves[idx]; int cx = ctxBefore(m); doMove(m); stMove[0] = m; stCtx[0] = cx;
      int al = top == -INF ? -INF : top - margin;
      int v = -search(-INF, top == -INF ? INF : -al, d - 1, 1, false, 0); undoMove(m);
      if(stopFlag){ complete = false; break; }
      if(top != -INF && v <= al) cur[idx] = al; else { cur[idx] = v; if(v > top) top = v; }
    }
    if(complete || !have){ for(int i = 0; i < skillN; i++) skillScores[i] = cur[i]; skillDepth = d; have = true; }
    if(!complete) break;
    for(int a = 1; a < skillN; a++){ int x = order[a], b = a - 1; while(b >= 0 && cur[order[b]] < cur[x]){ order[b + 1] = order[b]; b--; } order[b + 1] = x; }
    if(top >= MATE - 2*d && d >= 2) break;
    if(px_now() - tStart >= cfg.ms*0.45) break;
  }
  qmax = 99; stopFlag = false;
}
static Move skillPick(const SkillCfg& cfg, int style, int& outScore){
  int top = -INF; Move topM = skillMoves[0]; for(int i = 0; i < skillN; i++) if(skillScores[i] > top){ top = skillScores[i]; topM = skillMoves[i]; }
  outScore = top; if(top >= MATE_IN_MAX && rnd01() >= cfg.mate) return topM;
  bool slip = rnd01() < cfg.oops; double T = slip ? cfg.T*2 + 30 : cfg.T; int arr[256], bs = -INF;
  for(int i = 0; i < skillN; i++){
    int s0; if(slip){ doMove(skillMoves[i]); s0 = -evaluate(); undoMove(skillMoves[i]); } else s0 = skillScores[i];
    if(s0 >= MATE_IN_MAX && cfg.mate > 0 && rnd01() < cfg.mate) s0 = 600;
    int s = s0 + styleBonus(skillMoves[i], style); if(s > 3000) s = 3000; if(s < -3000) s = -3000; arr[i] = s; if(s > bs) bs = s;
  }
  double w[256], tot = 0; double tt = T < 0.5 ? 0.5 : T; for(int i = 0; i < skillN; i++){ double x = (bs - arr[i]) / tt; if(x > 60) x = 60; w[i] = pexp(-x); tot += w[i]; }
  double r = rnd01()*tot; for(int i = 0; i < skillN; i++){ r -= w[i]; if(r <= 0) return skillMoves[i]; }
  return skillMoves[0];
}

/* ---------- ABI ---------- */
static S32 io[8192]; static bool inited = false;
extern "C" {
__attribute__((visibility("default"))) void px_init(){
  if(!inited){ inited = true; initZobrist(); initTables(); initCastleMask(); defaultParams(); initSearchTables(); }
  rebuildParams(); ttClear(); zero(hist, sizeof(hist)); zero(chist, sizeof(chist)); zero(cmv, sizeof(cmv)); sp = 0;
}
__attribute__((visibility("default"))) S32* px_io(){ return io; }
__attribute__((visibility("default"))) S32 px_perft(S32 d){ setupIO(io, 0); halfm = io[67]; return (S32)perft(d); }
__attribute__((visibility("default"))) void px_search(){
  int nreps = io[78]; if(nreps < 0) nreps = 0; if(nreps > 100) nreps = 100;
  int mode = io[69]; double ms = io[70]; int maxd = io[71] ? io[71] : 64; if(maxd > 100) maxd = 100;
  SkillCfg cfg; cfg.depth = maxd; cfg.qd = io[72]; cfg.ms = ms; cfg.T = io[73]/1000.0; cfg.oops = io[74]/1000.0; cfg.mate = io[75]/1000.0; int style = io[76];
  rngState ^= ((U64)(U32)io[77] << 17) | 1; rnd64();
  U64 reps[100]; int nr = 0;
  for(int i = 0; i < nreps; i++){ setupIO(io, 100 + i*67); reps[nr++] = gkey; }
  setupIO(io, 0); halfm = io[67]; fullm = io[68];
  if(nr && reps[nr - 1] == gkey) nr--;
  for(int i = 0; i < nr; i++) keyHist[i] = reps[i];
  sp = nr; keyHist[sp] = gkey; rootHp = sp;
  Move legal[256]; int nl = legalList(legal);
  if(!nl){ io[6] = 0; io[5] = 0; io[4] = 0; io[3] = 0; return; }
  resetSearch(); Move mv = legal[0]; int score = 0, depth = 0;
  if(mode == 0) mv = legal[(int)(rnd01()*nl) % nl];
  else if(mode == 1){ if(cfg.ms < 20) cfg.ms = 20; skillSearch(cfg); mv = skillPick(cfg, style, score); depth = skillDepth; }
  else { double hard = ms*OPT.hard, soft = ms*OPT.soft; if(hard < 8) hard = 8; if(soft < 5) soft = 5; Result r = think(maxd, soft, hard); mv = r.move; score = r.score; depth = r.depth; }
  int f = mFrom(mv) ^ 56, t = mTo(mv) ^ 56, pr = mType(mv) == MT_PROMO ? mPromo(mv) : 0;
  io[0] = f; io[1] = t; io[2] = pr; io[3] = score; io[4] = depth; io[5] = (S32)nodes; io[6] = 1;
}
}

#ifdef PX_NATIVE
// ---- native test driver: reads whitespace separated ints from stdin. cmd 1 = px_init, 2 = search (followed by n ints written to io from index 0), 3 = perft depth,
//      4 = set option (name index, value), 5 = quit. Replies on stdout.
int main(int argc, char** argv){
  setvbuf(stdout, NULL, _IOFBF, 1 << 16);
  for(int i = 1; i < argc; i++){ if(!strcmp(argv[i], "--soft") && i + 1 < argc) OPT.soft = atof(argv[++i]); }
  px_init(); int cmd;
  while(scanf("%d", &cmd) == 1){
    if(cmd == 1) px_init();
    else if(cmd == 2){ int n; scanf("%d", &n); zero(io, sizeof(io)); for(int i = 0; i < n; i++) scanf("%d", &io[i]); px_search(); printf("%d %d %d %d %d %d %d\n", io[0], io[1], io[2], io[3], io[4], io[5], io[6]); fflush(stdout); }
    else if(cmd == 3){ int d; scanf("%d", &d); int n = 69; zero(io, sizeof(io)); for(int i = 0; i < n; i++) scanf("%d", &io[i]); printf("%d\n", px_perft(d)); fflush(stdout); }
    else if(cmd == 4){ int k, v; scanf("%d %d", &k, &v); PS[k] = v; rebuildParams(); }
    else break;
  }
  return 0;
}
#endif
