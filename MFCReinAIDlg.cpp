// MFCReinAIDlg.cpp

#include "pch.h"
#include "framework.h"
#include "MFCReinAI.h"
#include "MFCReinAIDlg.h"
#include "afxdialogex.h"

#include <cmath>
#include <cstdlib>

#ifdef _DEBUG
#define new DEBUG_NEW
#endif

// =============================
// 생성자
// =============================
CMFCReinAIDlg::CMFCReinAIDlg(CWnd* pParent)
    : CDialogEx(IDD_MFCREINAI_DIALOG, pParent)
{
    m_hIcon = AfxGetApp()->LoadIcon(IDR_MAINFRAME);
}

// =============================
// 메시지 맵
// =============================
BEGIN_MESSAGE_MAP(CMFCReinAIDlg, CDialogEx)
    ON_WM_SYSCOMMAND()
    ON_WM_PAINT()
    ON_WM_QUERYDRAGICON()
    ON_WM_TIMER()
END_MESSAGE_MAP()

// =============================
// DoDataExchange
// =============================
void CMFCReinAIDlg::DoDataExchange(CDataExchange* pDX)
{
    CDialogEx::DoDataExchange(pDX);
}

// =============================
// 초기화
// =============================
BOOL CMFCReinAIDlg::OnInitDialog()
{
    CDialogEx::OnInitDialog();

    InitConsole();

    SetIcon(m_hIcon, TRUE);
    SetIcon(m_hIcon, FALSE);

    SetWindowPos(
        NULL,
        100, 100,
        1280, 720,
        SWP_NOZORDER
    );

    ResetGame();

    SetTimer(1, 5, NULL);

    return TRUE;
}

void CMFCReinAIDlg::InitConsole()
{
    if (!AllocConsole()) return;

    FILE* pFile;
    freopen_s(&pFile, "CONOUT$", "w", stdout);
    freopen_s(&pFile, "CONOUT$", "w", stderr);

    std::ios::sync_with_stdio();

    printf("==========================================\n");
    printf("   AI Training Monitor Console Started    \n");
    printf("==========================================\n\n");
}

static double MinD(double a, double b)
{
    return a < b ? a : b;
}

static double MaxD(double a, double b)
{
    return a > b ? a : b;
}

static double ClampD(double value, double low, double high)
{
    if (value < low) return low;
    if (value > high) return high;
    return value;
}

// =============================
// 미로 생성
// MAX_SCORE에 따라 난이도를 단계적으로 올림
// =============================
void CMFCReinAIDlg::BuildMaze(const CRect& rect)
{
    m_walls.clear();

    const double w = (double)rect.Width();
    const double h = (double)rect.Height();
    const double t = 28.0;

    auto addWall = [&](double l, double top, double r, double bottom)
        {
            ObstacleRect wall;
            wall.left = ClampD(l, 0.0, w);
            wall.top = ClampD(top, 0.0, h);
            wall.right = ClampD(r, 0.0, w);
            wall.bottom = ClampD(bottom, 0.0, h);

            if (wall.right > wall.left && wall.bottom > wall.top)
                m_walls.push_back(wall);
        };

    // 1단계: 목표 먹는 행동부터 학습
    if (MAX_SCORE < 1)
    {
        return;
    }

    // 2단계: 벽 1개
    if (MAX_SCORE < 3)
    {
        addWall(w * 0.25, h * 0.18, w * 0.25 + t, h * 0.72);
        return;
    }

    // 3단계: 쉬운 미로
    if (MAX_SCORE < 6)
    {
        addWall(w * 0.18, h * 0.12, w * 0.18 + t, h * 0.78);
        addWall(w * 0.18, h * 0.32, w * 0.50, h * 0.32 + t);
        addWall(w * 0.36, h * 0.06, w * 0.36 + t, h * 0.46);
        return;
    }

    // 4단계: 중간 난이도
    if (MAX_SCORE < 10)
    {
        addWall(w * 0.18, h * 0.12, w * 0.18 + t, h * 0.78);
        addWall(w * 0.18, h * 0.32, w * 0.50, h * 0.32 + t);
        addWall(w * 0.36, h * 0.06, w * 0.36 + t, h * 0.46);
        addWall(w * 0.53, h * 0.30, w * 0.53 + t, h * 0.86);
        addWall(w * 0.74, h * 0.10, w * 0.74 + t, h * 0.55);
        return;
    }

    // 최종 난이도: 기존 미로
    addWall(w * 0.18, h * 0.12, w * 0.18 + t, h * 0.78);
    addWall(w * 0.18, h * 0.32, w * 0.50, h * 0.32 + t);
    addWall(w * 0.36, h * 0.06, w * 0.36 + t, h * 0.46);
    addWall(w * 0.53, h * 0.30, w * 0.53 + t, h * 0.92);
    addWall(w * 0.53, h * 0.70, w * 0.82, h * 0.70 + t);
    addWall(w * 0.74, h * 0.10, w * 0.74 + t, h * 0.55);
    addWall(w * 0.82, h * 0.42, w * 0.96, h * 0.42 + t);
}

bool CMFCReinAIDlg::IsCircleBlocked(double x, double y, double radius) const
{
    CRect rect;
    GetClientRect(&rect);

    if (x - radius < 0 || x + radius > rect.Width() ||
        y - radius < 0 || y + radius > rect.Height())
        return true;

    for (size_t i = 0; i < m_walls.size(); ++i)
    {
        const ObstacleRect& wall = m_walls[i];

        const double cx = ClampD(x, wall.left, wall.right);
        const double cy = ClampD(y, wall.top, wall.bottom);

        const double dx = x - cx;
        const double dy = y - cy;

        if (dx * dx + dy * dy <= radius * radius)
            return true;
    }

    return false;
}

double CMFCReinAIDlg::NearestWallDistance(double x, double y) const
{
    CRect rect;
    GetClientRect(&rect);

    double nearest = MinD(
        MinD(x, rect.Width() - x),
        MinD(y, rect.Height() - y)
    );

    for (size_t i = 0; i < m_walls.size(); ++i)
    {
        const ObstacleRect& wall = m_walls[i];

        const double dx = MaxD(MaxD(wall.left - x, 0.0), x - wall.right);
        const double dy = MaxD(MaxD(wall.top - y, 0.0), y - wall.bottom);

        const double dist = sqrt(dx * dx + dy * dy);
        nearest = MinD(nearest, dist);
    }

    return nearest;
}

// =============================
// 목표 배치
// MAX_SCORE가 낮을수록 가까운 목표부터 배치
// =============================
void CMFCReinAIDlg::PlaceTarget(const CRect& rect)
{
    const int margin = 70;

    const double w = (double)rect.Width();
    const double h = (double)rect.Height();
    const double screenDiag = sqrt(w * w + h * h);

    double minDist = 100.0;
    double maxDist = 220.0;

    if (MAX_SCORE >= 1)
    {
        minDist = 120.0;
        maxDist = 300.0;
    }

    if (MAX_SCORE >= 3)
    {
        minDist = 160.0;
        maxDist = 430.0;
    }

    if (MAX_SCORE >= 6)
    {
        minDist = 220.0;
        maxDist = 620.0;
    }

    if (MAX_SCORE >= 10)
    {
        minDist = MinD(w, h) * 0.30;
        maxDist = screenDiag;
    }

    for (int attempt = 0; attempt < 500; ++attempt)
    {
        const int rangeX = (int)MaxD(1.0, w - margin * 2.0);
        const int rangeY = (int)MaxD(1.0, h - margin * 2.0);

        const double x = (double)(rand() % rangeX) + margin;
        const double y = (double)(rand() % rangeY) + margin;

        const double dx = x - m_ball.x;
        const double dy = y - m_ball.y;
        const double dist = sqrt(dx * dx + dy * dy);

        if (dist < minDist || dist > maxDist)
            continue;

        if (IsCircleBlocked(x, y, 35.0))
            continue;

        if (NearestWallDistance(x, y) < 45.0)
            continue;

        m_ball.tx = x;
        m_ball.ty = y;
        return;
    }

    static const double dirs[8][2] =
    {
        { 1.0, 0.0 },
        { -1.0, 0.0 },
        { 0.0, 1.0 },
        { 0.0, -1.0 },
        { 0.707, 0.707 },
        { 0.707, -0.707 },
        { -0.707, 0.707 },
        { -0.707, -0.707 }
    };

    for (double d = 160.0; d <= 520.0; d += 80.0)
    {
        for (int i = 0; i < 8; ++i)
        {
            const double x = ClampD(m_ball.x + dirs[i][0] * d, margin, w - margin);
            const double y = ClampD(m_ball.y + dirs[i][1] * d, margin, h - margin);

            if (!IsCircleBlocked(x, y, 35.0) && NearestWallDistance(x, y) >= 45.0)
            {
                m_ball.tx = x;
                m_ball.ty = y;
                return;
            }
        }
    }

    m_ball.tx = w - 80.0;
    m_ball.ty = h - 80.0;
}

// =============================
// 게임 리셋
// =============================
void CMFCReinAIDlg::ResetGame()
{
    CRect rect;
    GetClientRect(&rect);

    BuildMaze(rect);

    m_ball.x = 70.0;
    m_ball.y = rect.Height() - 70.0;
    m_ball.vx = 0.0;
    m_ball.vy = 0.0;

    if (IsCircleBlocked(m_ball.x, m_ball.y, 14.0))
    {
        m_ball.x = 70.0;
        m_ball.y = 70.0;
    }

    PlaceTarget(rect);

    m_isDead = false;

    m_episodeCount++;
    m_episodeReturn = 0.0;
    m_episodeSteps = 0;

    MAX_SCORE = MAX_SCORE < m_score ? m_score : MAX_SCORE;
    m_score = 0;
}

// =============================
// 타이머 / 학습 루프
// =============================
void CMFCReinAIDlg::OnTimer(UINT_PTR nIDEvent)
{
    CRect rect;
    GetClientRect(&rect);

    int iterations = m_useAI ? m_iterations : 1;

    for (int i = 0; i < iterations; i++)
    {
        State s = m_ai.MakeState(
            m_ball.x, m_ball.y,
            m_ball.vx, m_ball.vy,
            m_ball.tx, m_ball.ty,
            rect.Width(), rect.Height(),
            m_walls
        );

        int action = m_useAI ? m_ai.GetAction(s) : GetManualAction();

        m_ball.fx = 0.0;
        m_ball.fy = 0.0;

        const double force = 0.9;

        if (action != -1)
        {
            switch (action)
            {
            case 0: m_ball.fy -= force; break;
            case 1: m_ball.fy += force; break;
            case 2: m_ball.fx -= force; break;
            case 3: m_ball.fx += force; break;
            }
        }

        const double prev_x = m_ball.x;
        const double prev_y = m_ball.y;
        const double target_x = m_ball.tx;
        const double target_y = m_ball.ty;

        double next_vx = (m_ball.vx + m_ball.fx) * 0.965;
        double next_vy = (m_ball.vy + m_ball.fy) * 0.965;
        double next_x = m_ball.x + next_vx;
        double next_y = m_ball.y + next_vy;

        const double prev_dist = sqrt(
            (prev_x - target_x) * (prev_x - target_x) +
            (prev_y - target_y) * (prev_y - target_y)
        );

        const double next_dist = sqrt(
            (next_x - target_x) * (next_x - target_x) +
            (next_y - target_y) * (next_y - target_y)
        );

        const double prev_wall_dist = NearestWallDistance(prev_x, prev_y);
        const double next_wall_dist = NearestWallDistance(next_x, next_y);

        const bool hitWall = IsCircleBlocked(next_x, next_y, 12.0);
        const bool hitGoal = (!hitWall && next_dist < 35.0);

        m_episodeSteps++;

        bool timeout = false;

        if (!hitGoal && !hitWall && m_episodeSteps >= m_maxEpisodeSteps)
        {
            timeout = true;
        }

        const bool done = hitGoal || hitWall || timeout;

        // =============================
        // 보상 계산
        // =============================
        double reward = 0.0;

        const double progress = prev_dist - next_dist;
        const double speed = sqrt(next_vx * next_vx + next_vy * next_vy);

        const double target_dx = target_x - prev_x;
        const double target_dy = target_y - prev_y;
        const double target_len = sqrt(target_dx * target_dx + target_dy * target_dy) + 1e-6;

        const double toward_target_speed =
            (next_vx * target_dx + next_vy * target_dy) / target_len;

        const double wall_delta = next_wall_dist - prev_wall_dist;

        // 기존 130.0은 미로 기준으로 너무 넓음.
        // 미로에서는 벽 근처를 지나가야 하므로 충돌 직전 위주로만 패널티.
        const double warningWall = 45.0;
        const double criticalWall = 24.0;

        const double danger =
            ClampD((warningWall - next_wall_dist) / warningWall, 0.0, 1.0);

        const double criticalDanger =
            ClampD((criticalWall - next_wall_dist) / criticalWall, 0.0, 1.0);

        // 시간 패널티
        reward -= 0.005;

        // 목표 접근 보상
        reward += progress * 0.22;

        // 목표 방향 속도 보상
        if (toward_target_speed > 0.0)
            reward += toward_target_speed * 0.018;

        // 약한 거리 패널티
        reward -= next_dist / 9000.0;

        // 벽에서 멀어지면 약간 보상, 가까워지면 약간 패널티
        if (wall_delta > 0.0)
            reward += MinD(wall_delta, 5.0) * 0.006;
        else
            reward += MaxD(wall_delta, -5.0) * 0.012;

        // 벽 패널티는 진짜 가까울 때만
        reward -= danger * danger * 0.8;
        reward -= criticalDanger * criticalDanger * 5.0;

        // 벽 근처에서 빠르게 움직이는 행동 억제
        reward -= speed * danger * 0.035;

        // 정지 방지
        if (speed < 0.08 && progress < 0.01 && !hitGoal)
            reward -= 0.025;

        // 목표 성공 보상
        if (hitGoal)
        {
            const double speedBonus =
                ClampD(
                    (double)(m_maxEpisodeSteps - m_episodeSteps) / (double)m_maxEpisodeSteps,
                    0.0,
                    1.0
                );

            reward += 45.0;
            reward += speedBonus * 20.0;
            reward += ClampD((double)m_score, 0.0, 10.0) * 1.0;
        }

        // 벽 충돌
        if (hitWall)
        {
            reward -= 70.0;
            m_isDead = true;
        }

        // 시간 초과
        if (timeout)
        {
            reward -= 12.0;
        }

        reward = ClampD(reward, -90.0, 90.0);

        // 중요:
        // 목표를 먹었더라도 next_s는 "기존 목표" 기준으로 만든다.
        // PlaceTarget은 StoreTransition 이후에 한다.
        State next_s = m_ai.MakeState(
            next_x, next_y,
            next_vx, next_vy,
            target_x,
            target_y,
            rect.Width(), rect.Height(),
            m_walls
        );

        if (m_useAI)
        {
            m_ai.StoreTransition(s, action, reward, next_s, done);
        }

        m_episodeReturn += reward;

        // 실제 위치 반영
        m_ball.vx = next_vx;
        m_ball.vy = next_vy;
        m_ball.x = next_x;
        m_ball.y = next_y;

        if (hitGoal)
        {
            m_score++;

            if (MAX_SCORE < m_score)
                MAX_SCORE = m_score;

            // PPO 기준으로는 목표 1개 먹기를 done 처리했지만,
            // 게임 화면은 계속 이어간다.
            m_episodeSteps = 0;

            PlaceTarget(rect);
            m_isDead = false;
        }
        else if (hitWall || timeout)
        {
            ResetGame();
        }

        // 학습
        if (m_useAI && m_ai.GetBufferSize() >= 1024)
        {
            static int train_call_gap = 0;

            if ((train_call_gap++ % 8) == 0)
            {
                m_ai.Train();
            }
        }
    }

    Invalidate(FALSE);
    CDialogEx::OnTimer(nIDEvent);
}

// =============================
// 화면 출력
// =============================
void CMFCReinAIDlg::OnPaint()
{
    CPaintDC dc(this);

    CRect rect;
    GetClientRect(&rect);

    CDC memDC;
    memDC.CreateCompatibleDC(&dc);

    CBitmap bmp;
    bmp.CreateCompatibleBitmap(&dc, rect.Width(), rect.Height());
    memDC.SelectObject(&bmp);

    memDC.FillSolidRect(rect, RGB(30, 30, 35));

    memDC.SelectStockObject(DC_BRUSH);

    memDC.SetDCBrushColor(RGB(75, 85, 100));

    for (size_t i = 0; i < m_walls.size(); ++i)
    {
        const ObstacleRect& wall = m_walls[i];

        memDC.Rectangle(
            (int)wall.left,
            (int)wall.top,
            (int)wall.right,
            (int)wall.bottom
        );
    }

    // 목표
    memDC.SetDCBrushColor(RGB(200, 50, 50));
    memDC.Ellipse(
        (int)m_ball.tx - 20,
        (int)m_ball.ty - 20,
        (int)m_ball.tx + 20,
        (int)m_ball.ty + 20
    );

    // 공
    memDC.SetDCBrushColor(m_isDead ? RGB(100, 100, 100) : RGB(255, 255, 255));
    memDC.Ellipse(
        (int)m_ball.x - 12,
        (int)m_ball.y - 12,
        (int)m_ball.x + 12,
        (int)m_ball.y + 12
    );

    CString str;
    str.Format(_T("Score: %d, MAX: %d"), m_score, MAX_SCORE);

    memDC.SetTextColor(RGB(255, 255, 255));
    memDC.SetBkMode(TRANSPARENT);
    memDC.TextOutW(10, 10, str);

    CString info;
    info.Format(
        _T("Episode: %d  Loss: %.4f  Buffer: %d"),
        m_episodeCount,
        m_ai.GetLastLoss(),
        m_ai.GetBufferSize()
    );

    memDC.TextOutW(10, 30, info);

    CString returnStr;
    returnStr.Format(
        _T("Return: %.2f  Step: %d/%d  AI: %s  Iter: %d"),
        m_episodeReturn,
        m_episodeSteps,
        m_maxEpisodeSteps,
        m_useAI ? _T("ON") : _T("OFF"),
        m_iterations
    );

    memDC.TextOutW(10, 50, returnStr);

    if (!m_episodeLog.IsEmpty())
    {
        memDC.SetTextColor(RGB(0, 255, 0));
        memDC.TextOutW(10, 60, m_episodeLog);
    }

    dc.BitBlt(
        0, 0,
        rect.Width(),
        rect.Height(),
        &memDC,
        0, 0,
        SRCCOPY
    );
}

// =============================
HCURSOR CMFCReinAIDlg::OnQueryDragIcon()
{
    return static_cast<HCURSOR>(m_hIcon);
}

// =============================
// 키 입력
// =============================
BOOL CMFCReinAIDlg::PreTranslateMessage(MSG* pMsg)
{
    if (pMsg->message == WM_KEYDOWN)
    {
        if (pMsg->wParam == VK_UP) m_keys[0] = true;
        if (pMsg->wParam == VK_DOWN) m_keys[1] = true;
        if (pMsg->wParam == VK_LEFT) m_keys[2] = true;
        if (pMsg->wParam == VK_RIGHT) m_keys[3] = true;

        if (pMsg->wParam == '1') m_iterations = 1;
        if (pMsg->wParam == '2') m_iterations = 5;
        if (pMsg->wParam == '3') m_iterations = 10;
        if (pMsg->wParam == '4') m_iterations = 20;
        if (pMsg->wParam == '5') m_iterations = 30;

        // 요청대로 4번 수정 사항은 제외.
        // 기존 500 그대로 유지.
        if (pMsg->wParam == '6') m_iterations = 500;

        if (pMsg->wParam == VK_SPACE)
            m_useAI = !m_useAI;
    }
    else if (pMsg->message == WM_KEYUP)
    {
        if (pMsg->wParam == VK_UP) m_keys[0] = false;
        if (pMsg->wParam == VK_DOWN) m_keys[1] = false;
        if (pMsg->wParam == VK_LEFT) m_keys[2] = false;
        if (pMsg->wParam == VK_RIGHT) m_keys[3] = false;
    }

    return CDialogEx::PreTranslateMessage(pMsg);
}

int CMFCReinAIDlg::GetManualAction()
{
    if (m_keys[0]) return 0;
    if (m_keys[1]) return 1;
    if (m_keys[2]) return 2;
    if (m_keys[3]) return 3;

    return -1;
}