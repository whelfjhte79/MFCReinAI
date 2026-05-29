//MFCReinAIDlg.h
#pragma once

#include "CoreAI.h"
#include <iostream>
#include <fcntl.h>
#include <io.h>
#include <vector>
struct BallState
{
    double x, y;
    double vx, vy;
    double tx, ty;
    double fx, fy;
};

class CMFCReinAIDlg : public CDialogEx
{
public:
    CMFCReinAIDlg(CWnd* pParent = nullptr);

#ifdef AFX_DESIGN_TIME
    enum { IDD = IDD_MFCREINAI_DIALOG };
#endif
public:
    void InitConsole();
protected:
    virtual void DoDataExchange(CDataExchange* pDX);
    virtual BOOL OnInitDialog();

    afx_msg void OnTimer(UINT_PTR nIDEvent);
    afx_msg void OnPaint();
    afx_msg HCURSOR OnQueryDragIcon();
    virtual BOOL PreTranslateMessage(MSG* pMsg);

    DECLARE_MESSAGE_MAP()

private:
    HICON m_hIcon;
    // =============================
    // Episode Tracking
    // =============================
    int m_episodeCount = 0;
    double m_episodeReturn = 0.0;
    // =============================
// Episode Log (화면 표시용)
// =============================
    CString m_episodeLog;
public:
    BallState m_ball;

    int m_score = 0;
    int MAX_SCORE = 0;
    bool m_isDead = false;

    CoreAI m_ai;
    bool m_useAI = false;

    bool m_keys[4] = { false,false,false,false };
    int m_iterations = 1;
    int m_episodeSteps = 0;
    int m_maxEpisodeSteps = 1600;
    std::vector<ObstacleRect> m_walls;

    void ResetGame();
    int GetManualAction();
    void BuildMaze(const CRect& rect);
    void PlaceTarget(const CRect& rect);
    bool IsCircleBlocked(double x, double y, double radius) const;
    double NearestWallDistance(double x, double y) const;
};

/*#pragma once

#include "CoreAI.h"

struct BallState
{
    double x, y;
    double vx, vy;
    double tx, ty;
    double fx, fy;

    BallState()
    {
        x = 100.0;
        y = 100.0;
        vx = 0.0;
        vy = 0.0;
        tx = 400.0;
        ty = 300.0;
        fx = 0.0;
        fy = 0.0;
    }
};

class CMFCReinAIDlg : public CDialogEx
{
public:
    CMFCReinAIDlg(CWnd* pParent = nullptr);

#ifdef AFX_DESIGN_TIME
    enum { IDD = IDD_MFCREINAI_DIALOG };
#endif

protected:
    virtual void DoDataExchange(CDataExchange* pDX);
    virtual BOOL OnInitDialog();

    afx_msg void OnTimer(UINT_PTR nIDEvent);
    afx_msg void OnPaint();
    afx_msg HCURSOR OnQueryDragIcon();
    virtual BOOL PreTranslateMessage(MSG* pMsg);

    DECLARE_MESSAGE_MAP()
private:
    HICON m_hIcon;   // 🔥 반드시 필요
public:

    BallState m_ball;

    int  m_score = 0;
    bool m_isDead = false;

    // 🔥 여기로 이동 (클래스 내부)
    CoreAI m_ai;
    bool m_useAI = false;

    bool m_keys[4] = { false,false,false,false };

    void ResetGame();
};*/
