from playwright.sync_api import sync_playwright, expect

def test_homepage(page):
    page.goto("http://localhost:5000")

    # Check title
    expect(page).to_have_title("Parkinson's Disease Detection")

    # Check buttons exist
    expect(page.get_by_role("button", name="Start Recording")).to_be_visible()
    expect(page.get_by_role("button", name="Upload File")).to_be_visible()

    # Take screenshot of homepage
    page.screenshot(path="verification/homepage.png")

if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        try:
            test_homepage(page)
        finally:
            browser.close()
