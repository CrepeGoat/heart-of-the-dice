import { loadDistributionModule } from './distr';

const app = document.querySelector<HTMLDivElement>('#app')!;
const pre = document.createElement('pre');
app.replaceChildren(pre);

try {
    const distr = await loadDistributionModule();
    const { offset, probs } = distr.calcProbs(6, 3, 1, false);
    pre.textContent = JSON.stringify({ offset, probs: Array.from(probs) }, null, 2);
} catch (error) {
    pre.textContent = String(error);
}
