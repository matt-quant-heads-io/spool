"""Run with python -m unittest tests.browser after installing Playwright and Chromium."""

import os
import tempfile
import unittest
from pathlib import Path

from playwright.async_api import async_playwright, expect

from tests.demo import demo_site


class BrowserTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.demo, self.url = await self.enterAsyncContext(demo_site(self.directory))
        playwright = await self.enterAsyncContext(async_playwright())
        browser = await playwright.chromium.launch(
            executable_path=os.getenv("SPOOL_CHROMIUM")
        )
        self.addAsyncCleanup(browser.close)
        self.page = await browser.new_page(reduced_motion="reduce")
        self.page.set_default_timeout(15000)
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.on("response", self.check_response)

    def check_response(self, response):
        if response.url.startswith(self.url + "api/") and response.status >= 400:
            self.errors.append(f"{response.status} {response.url}")

    async def asyncTearDown(self):
        self.assertFalse(self.errors)

    async def test_custom_task_runs_without_a_contract_and_reopens_from_history(self):
        page = self.page
        await page.set_viewport_size({"width": 390, "height": 844})
        await page.goto(self.url)
        await page.locator("#source").select_option("text")
        await expect(page.locator("#evidence")).to_be_visible()
        await page.locator("#recursive").click()
        await page.locator("#question").fill("Why did checkout fail?")
        evidence = "DNS worked. All 100 database slots were busy.\n" * 125
        await page.locator("#evidence").fill(evidence)
        self.assertTrue(await page.evaluate("document.documentElement.scrollWidth <= innerWidth"))
        await page.locator("#choices").fill("DNS failure\ndatabase limit")
        await page.locator("#send").click()
        await expect(page.locator("#answer")).to_have_text("database limit")
        await expect(page.locator("#plot")).to_be_hidden()
        await expect(page.locator("#contract")).to_be_hidden()
        await page.locator("#followup").click()
        await page.locator("#debate").click()
        await expect(page.locator("#evidence")).to_have_value(evidence)
        await page.reload()
        await page.locator("#source").select_option("text")
        await page.locator("#evidence").fill("Unrelated draft")
        await page.locator("#history").click()
        await page.locator("#chats button").filter(has_text="checkout").click()
        await expect(page.locator("#answer")).to_have_text("database limit")
        await expect(page.locator("#evidence")).to_have_value("")
        await expect(page.locator("#distribution")).to_have_text("Specialist reports")
        await expect(page.locator("#verified")).to_have_text("6 counted")
        await expect(page.locator("#votes")).to_contain_text("exhausted connection slots")
        await expect(page.locator("#posts")).to_contain_text("database limit")
        await expect(page.locator("#posts")).not_to_contain_text("undefined%")

    async def test_chat_all_protocols_and_saved_results(self):
        page = self.page
        await page.goto(self.url)
        modes = {
            "peer_to_peer": "Final answers",
            "hierarchical": "Worker estimates",
            "debate": "After the debate",
            "recursive": "Specialist reports",
            "committee": "Group forecasts",
        }
        for name, heading in modes.items():
            with self.subTest(protocol=name):
                await page.locator("#new").click()
                await page.locator("#" + name).click()
                question = f"Review NVIDIA earnings with {name}"
                await page.locator("#question").fill(question)
                async with page.expect_response(
                    lambda res: (
                        res.url == self.url + "api/research"
                        and res.request.method == "POST"
                    )
                ) as submitted:
                    await page.locator("#send").click()
                response = await submitted.value
                self.assertEqual(response.status, 202)
                self.assertEqual((await response.json())["protocol"], name)
                await expect(page.locator("#result")).to_be_visible(timeout=30000)
                await expect(page.locator("#asked")).to_have_text(question)
                await expect(page.locator("#distribution")).to_have_text(heading)
                await expect(page.locator("#answer")).to_contain_text("51%")
                await expect(page.locator("#posts tr").first).to_be_visible()
                if name == "peer_to_peer":
                    await expect(page.locator("#verified")).to_contain_text(
                        "16 counted"
                    )
                    await page.locator("#next").click()
                    await expect(page.locator("#matches")).to_contain_text("11–16")
                    await page.locator("#find").fill("agent-00002")
                    await expect(page.locator("#posts tr")).to_have_count(1)
                    await expect(page.locator("#posts")).to_contain_text("agent-00002")
        await page.reload()
        await page.locator("#history").click()
        await expect(page.locator("#chats button")).to_have_count(5)
        await page.locator("#chats button").filter(has_text="peer_to_peer").click()
        await expect(page.locator("#verified")).to_contain_text("16 counted")

    async def test_mobile_dashboard_board_inbox_and_history(self):
        page = self.page
        await page.set_viewport_size({"width": 390, "height": 844})
        await page.goto(self.url + "dashboard")
        await page.locator("#start").click()
        await expect(page.locator("#phase")).to_have_text("Run complete", timeout=30000)
        await expect(page.locator("#consensus")).to_contain_text("54%")
        await page.locator('[data-tab="Messages"]').click()
        await page.locator('[data-filter="Board"]').click()
        authors = page.locator('#report [aria-label^="Inspect agent"]')
        await expect(authors).to_have_count(len(self.demo.settings["agents"]))
        await authors.first.click()
        await expect(page.locator("#dialog")).to_contain_text("Inbox · 2")
        await page.keyboard.press("Escape")
        await page.locator('[data-action="history"]').click()
        await page.locator("[data-run]").first.click()
        await expect(page.locator("#phase")).to_have_text("Run complete")
        self.assertTrue(
            await page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        )
