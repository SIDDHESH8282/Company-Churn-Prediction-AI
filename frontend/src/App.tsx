import { BrowserRouter, Route, Routes } from 'react-router-dom'
import { ProfileProvider } from './context/ProfileContext'
import { DashboardLayout } from './layouts/DashboardLayout'
import { OverviewPage } from './pages/OverviewPage'
import { CustomersPage } from './pages/CustomersPage'
import { CustomerProfilePage } from './pages/CustomerProfilePage'
import { PredictPage } from './pages/PredictPage'
import { AdvisorPage } from './pages/AdvisorPage'
import { SegmentsPage } from './pages/SegmentsPage'
import { AnalyticsPage } from './pages/AnalyticsPage'
import { SimulatorPage } from './pages/SimulatorPage'
import { ModelsPage } from './pages/ModelsPage'
import { DatasetsPage } from './pages/DatasetsPage'

export default function App() {
  return (
    <ProfileProvider>
      <BrowserRouter>
        <DashboardLayout>
          <Routes>
            <Route path="/" element={<OverviewPage />} />
            <Route path="/customers" element={<CustomersPage />} />
            <Route path="/customers/:customerId" element={<CustomerProfilePage />} />
            <Route path="/predict" element={<PredictPage />} />
            <Route path="/advisor" element={<AdvisorPage />} />
            <Route path="/segments" element={<SegmentsPage />} />
            <Route path="/analytics" element={<AnalyticsPage />} />
            <Route path="/simulator" element={<SimulatorPage />} />
            <Route path="/models" element={<ModelsPage />} />
            <Route path="/datasets" element={<DatasetsPage />} />
          </Routes>
        </DashboardLayout>
      </BrowserRouter>
    </ProfileProvider>
  )
}
